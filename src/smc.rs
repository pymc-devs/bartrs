//! Pure SMC step function for BART tree proposals.

use std::sync::Arc;

use numpy::ndarray::{Array, ArrayView1, Array1, Ix2};
use rand::Rng;
use rand::distr::weighted::WeightedIndex;
use rand_distr::{Distribution};

use crate::config::BartConfig;
use crate::data::{DataView, NotNan};
use crate::particle::{Particle};
use crate::resampling::ResamplingStrategy;
use crate::splitting::SplitRules;
use crate::tree::TreeArrays;
use crate::update::{MutationDecision, TreeProposal};
use crate::weight::WeightFn;
use crate::response::{LeafProposal, ResponseStrategy};

/// Diagnostics from a single SMC tree step.
pub struct SmcStepInfo {
    pub log_likelihood: f64,
    pub acceptance_count: usize,
}

/// Run one SMC step to produce a new tree.
pub fn smc_step<R, W>(
    rng: &mut impl Rng,
    sum_trees: &Array<f64, Ix2>,
    config: &BartConfig,
    data: &DataView,
    split_rules: &[SplitRules],
    resampling: &R,
    weight_fn: &W,
    current_tree: TreeArrays,
    leaf_sd: &Array1<f64>,
    response: &dyn ResponseStrategy,
) -> (TreeArrays, SmcStepInfo)
where
    R: ResamplingStrategy,
    W: WeightFn,
{
    let n_samples = data.n_samples();
    let init_leaf_value = data.y.mean().unwrap_or(0.0) / config.n_trees as f64;

    let mut particles: Vec<Particle> = (0..config.n_particles)
        .map(|i| {
            if i == 0 {
                Particle::from_reference(current_tree.clone(), n_samples, current_tree.max_depth)
            } else {
                Particle::new(init_leaf_value, n_samples, config.max_depth, config.n_outputs)
            }
        })
        .collect();

    let n_non_ref = config.n_particles - 1;
    let mut inner_weights = vec![0.0f64; n_non_ref];
    let mut acceptance_count = 0;


    let mut sum_trees_noi = Array::zeros((config.n_outputs, n_samples));
    let mut current_tree_pred = Array::zeros((config.n_outputs, n_samples));
    current_tree.predict_training_into_multi(&mut current_tree_pred, Some(data.x));
    sum_trees_noi.assign(sum_trees);
    sum_trees_noi -= &current_tree_pred;

    let mut predictions_buf = Array::zeros((config.n_outputs, n_samples));
    let mut ancestors_buf: Vec<usize> = Vec::with_capacity(n_non_ref);
    let mut scratch_particles: Vec<Particle> = Vec::with_capacity(n_non_ref);
    let mut mutated = vec![false; n_non_ref];

    while particles[1..].iter().any(|p| p.has_expandable_nodes()) {
        mutated.iter_mut().for_each(|m| *m = false);
        for (i, particle) in particles[1..].iter_mut().enumerate() {
            if let Some(node_idx) = particle.peek_next_expandable() {
                let node_idx = node_idx as usize;

                match propose_mutation(
                    rng,
                    particle,
                    node_idx,
                    sum_trees,
                    config,
                    data,
                    split_rules,
                    leaf_sd,
                    response,
                ) {
                    MutationDecision::Accept(proposal) => {
                        particle.pop_next_expandable();
                        particle.apply_mutation(&proposal, data.x);
                        acceptance_count += 1;
                        mutated[i] = true;
                    }
                    MutationDecision::Reject => {
                        particle.pop_next_expandable();
                    }
                } 
            }
        }

        for (i, particle) in particles[1..].iter_mut().enumerate() {
            if mutated[i] {
                predictions_buf.fill(0.0);
                particle.tree.predict_training_into_multi(&mut predictions_buf, Some(data.x));
                predictions_buf += &sum_trees_noi;
                let flat: Vec<f64> = predictions_buf.iter().copied().collect();
                particle.log_weight = weight_fn.log_weight(&flat);
            }
        }

        inner_weights.copy_from_slice(&particles[1..].iter().map(|p| p.log_weight).collect::<Vec<f64>>());

        normalize_weights_inplace(&mut inner_weights);

        resampling.resample_into(rng, &inner_weights, &mut ancestors_buf);
        scratch_particles.clear();
        scratch_particles.extend(ancestors_buf.iter().map(|&idx| particles[1 + idx].clone()));
        particles.truncate(1);
        particles.append(&mut scratch_particles);
    }

    let mut log_weights = vec![0.0f64; config.n_particles];
    for (i, particle) in particles.iter().enumerate() {
        predictions_buf.fill(0.0);
        particle.tree.predict_training_into_multi(&mut predictions_buf, Some(data.x));
        predictions_buf += &sum_trees_noi;
        let flat: Vec<f64> = predictions_buf.iter().copied().collect();
        log_weights[i] = weight_fn.log_weight(&flat);
    }

    let mut weights = log_weights.clone();

    normalize_weights_inplace(&mut weights);

    let dist = WeightedIndex::new(&weights).unwrap();
    let selected_idx = dist.sample(rng);

    let selected_log_like = log_weights[selected_idx];

    let selected_particle = particles.swap_remove(selected_idx);
    // Drop remaining particles now so their Arc refs are released before try_unwrap.
    drop(particles);
    let final_tree = match Arc::try_unwrap(selected_particle.tree) {
        Ok(tree) => tree,
        Err(arc) => (*arc).clone(),
    };

    let info = SmcStepInfo {
        log_likelihood: selected_log_like,
        acceptance_count,
    };

    (final_tree, info)
}

/// Propose a mutation for a particle at a given node.
fn propose_mutation(
    rng: &mut impl Rng,
    particle: &Particle,
    node_idx: usize,
    sum_trees: &Array<f64, Ix2>,
    config: &BartConfig,
    data: &DataView,
    split_rules: &[SplitRules],
    leaf_sd: &Array1<f64>,
    response: &dyn ResponseStrategy,
) -> MutationDecision {
    let depth = particle.tree.get_depth(node_idx);
    if depth == 0 {
        // continue;
    } else {
        let prob_not_expanding = 1.0 - (config.alpha * (1.0 + depth as f64).powf(-config.beta));
        if prob_not_expanding > rng.random::<f64>() {
            return MutationDecision::Reject;
        }
    }

    let node_samples = particle.leaf_samples(node_idx);
    if node_samples.is_empty() {
        return MutationDecision::Reject;
    }

    let split_var = if let Some(ref probs) = config.splitting_probs {
        sample_feature_from_probs(rng, probs.as_slice().unwrap())
    } else {
        rng.random_range(0..data.n_features())
    };

    let col = data.x.column(split_var);
    let feature_values = node_samples
        .iter()
        .map(|&s| unsafe { *col.uget(s as usize) })
        .filter( |&v| v.is_valid());


    let split_strategy = &split_rules[split_var];
    let split_val = match split_strategy.sample_split_value(rng, feature_values) {
        Some(v) => v,
        None => return MutationDecision::Reject,
    };

    let leaf_proposal = propose_leaf_values(
        rng,
        &node_samples,
        &col,
        split_val,
        sum_trees,
        config,
        leaf_sd,
        response,
        split_var as u32,
        node_idx,
    );

    MutationDecision::Accept(TreeProposal {
        leaf_proposal,
    })
    
}

fn propose_leaf_values(
    rng: &mut impl Rng,
    node_samples: &[u32],
    col: &ArrayView1<f64>,
    split_val: f64,
    sum_trees: &Array<f64, Ix2>,
    config: &BartConfig,
    leaf_sd: &Array1<f64>,
    response: &dyn ResponseStrategy,
    split_var: u32,
    node_idx: usize,
) -> LeafProposal {
    let n_outputs = config.n_outputs;
    let n_trees = config.n_trees;

    response.sample_leaf_proposal(
        rng,
        node_samples,
        col,
        sum_trees,
        leaf_sd,
        n_trees,
        n_outputs,
        split_val,
        split_var,
        node_idx,
    )
}

#[inline]
fn sample_feature_from_probs(rng: &mut impl Rng, cdf: &[f64]) -> usize {
    let total = match cdf.last().copied() {
        Some(t) if t > 0.0 => t,
        _ => return 0,
    };
    let u = rng.random::<f64>() * total;
    cdf.partition_point(|&c| c < u)
}

/// Normalize log-weights in-place using log-sum-exp for numerical stability.
pub fn normalize_weights_inplace(weights: &mut [f64]) {
    let max_log_weight = weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    for w in weights.iter_mut() {
        *w = (*w - max_log_weight).exp();
    }

    let sum: f64 = weights.iter().sum();
    for w in weights.iter_mut() {
        *w /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    // Step CDF: zero up to `jump`, then constant at `total` from `jump` on.
    fn step_cdf(len: usize, jump: usize, total: f64) -> Vec<f64> {
        (0..len)
            .map(|i| if i < jump { 0.0 } else { total })
            .collect()
    }

    fn assert_step_cdf_samples_jump_feature(jump: usize, total: f64, seed: u64) {
        let cdf = step_cdf(5, jump, total);
        let mut rng = StdRng::seed_from_u64(seed);

        for _ in 0..1_000 {
            assert_eq!(sample_feature_from_probs(&mut rng, &cdf), jump);
        }
    }

    // Step CDF behaviour
    #[test]
    fn test_sample_feature_from_probs_step_cdf_first_feature() {
        assert_step_cdf_samples_jump_feature(0, 1.0, 3);
    }

    #[test]
    fn test_sample_feature_from_probs_step_cdf_middle_feature() {
        assert_step_cdf_samples_jump_feature(2, 1.0, 17);
    }

    #[test]
    fn test_sample_feature_from_probs_step_cdf_last_feature() {
        assert_step_cdf_samples_jump_feature(4, 1.0, 23);
    }

    #[test]
    fn test_sample_feature_from_probs_step_cdf_unnormalized_total() {
        // The CDF need not end at one; sampling scales by its last value.
        assert_step_cdf_samples_jump_feature(3, 2.5, 29);
    }

    #[test]
    fn test_sample_feature_from_probs_degenerate_cdf() {
        let mut rng = StdRng::seed_from_u64(31);

        assert_eq!(sample_feature_from_probs(&mut rng, &[]), 0);
        assert_eq!(sample_feature_from_probs(&mut rng, &[0.0, 0.0, 0.0]), 0);
    }

    #[test]
    fn test_sample_feature_from_probs_seeded_frequencies() {
        let cdf = [0.25, 0.5, 0.75, 1.0];
        let mut rng = StdRng::seed_from_u64(37);
        let mut counts = [0usize; 4];
        let repetitions = 20_000;

        for _ in 0..repetitions {
            let index = sample_feature_from_probs(&mut rng, &cdf);
            assert!(index < cdf.len());
            counts[index] += 1;
        }

        for (index, &count) in counts.iter().enumerate() {
            let observed = count as f64 / repetitions as f64;
            assert!(
                (observed - 0.25).abs() < 0.02,
                "index {index}: expected frequency 0.25, observed {observed}",
            );
        }
    }

    fn assert_sums_to_one(log_weights: &[f64]) {
        let mut weights = log_weights.to_vec();

        normalize_weights_inplace(&mut weights);

        assert_eq!(weights.len(), log_weights.len());
        assert!(
            weights
                .iter()
                .all(|w| w.is_finite() && (0.0..=1.0).contains(w)),
            "weights should be finite probabilities, got {weights:?}",
        );
        let sum: f64 = weights.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "weights should sum to one, got sum {sum} from {log_weights:?}",
        );
    }

    // Normalization sums to one
    #[test]
    fn test_normalize_weights_inplace_sums_to_one() {
        assert_sums_to_one(&[0.0, 0.0]);
        assert_sums_to_one(&[1.0, 2.0, 3.0, 4.0]);
        assert_sums_to_one(&[-5.0, 0.0, 5.0]);
        assert_sums_to_one(&[-100.0, -50.0, -1.0]);
        assert_sums_to_one(&[0.3, -1.2, 4.5, 0.0, -0.7, 2.2]);
    }

    #[test]
    fn test_normalize_weights_inplace_equal_weights_are_uniform() {
        let mut weights = [1.5, 1.5, 1.5, 1.5];

        normalize_weights_inplace(&mut weights);

        for w in weights {
            assert!((w - 0.25).abs() < 1e-12, "expected 0.25, got {w}");
        }
    }

    #[test]
    fn test_normalize_weights_inplace_known_values() {
        // exp(ln 2) : exp(0) = 2 : 1, so the normalized weights are 2/3 and 1/3.
        let mut weights = [2.0f64.ln(), 0.0];

        normalize_weights_inplace(&mut weights);

        assert!((weights[0] - 2.0 / 3.0).abs() < 1e-12);
        assert!((weights[1] - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_normalize_weights_inplace_single_weight() {
        let mut weights = [42.0];

        normalize_weights_inplace(&mut weights);

        assert_eq!(weights, [1.0]);
    }

    #[test]
    fn test_normalize_weights_inplace_large_log_weights_are_stable() {
        // Without the log-sum-exp shift these would overflow to infinity.
        let mut weights = [1_000.0, 1_000.0];

        normalize_weights_inplace(&mut weights);

        assert_eq!(weights, [0.5, 0.5]);
    }
}
