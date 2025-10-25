use rand::prelude::*;
use rand::rngs::SmallRng;
use rand_distr::Exp;
use rayon::prelude::*;
use statrs::statistics::{Data, OrderStatistics as _}; // for percentiles (small helper)

fn run_single_trial<R: Rng + ?Sized>(
    rng: &mut R,
    n: usize,
    fraction_stake_online: f64,
    loss_prob: f64,
    exp_lambda: f64,
) -> (usize, Vec<usize>) {
    // Generate weights ~ Exp(lambda)
    let exp = Exp::new(exp_lambda).unwrap();
    let weights: Vec<f64> = (0..n).map(|_| exp.sample(rng) * 10000.0).collect();
    let total_weight: f64 = weights.iter().sum();
    let threshold = 0.6 * total_weight;
    let stake_online = fraction_stake_online * total_weight;

    let mut recv_counts = vec![0usize; n]; // number of *received* packets processed until threshold (if reached)
    let mut reached = 0usize;

    #[allow(clippy::needless_range_loop)]
    for recv in 0..n {
        // Build permutation of senders excluding self
        let mut order: Vec<usize> = (0..n).filter(|&i| i != recv).collect();
        order.shuffle(rng);

        let mut online = 0.0;
        order.retain(|e| {
            online += weights[*e];
            online <= stake_online
        });

        let mut collected_notarize = 0.0;
        let mut recv_packets_notarize = 0usize;
        for &sender in &order {
            // simulate loss
            if !rng.gen_bool(loss_prob) {
                collected_notarize += weights[sender];
                recv_packets_notarize += 1;
                if collected_notarize >= threshold {
                    reached += 1;
                    break;
                }
            }
        }
        recv_counts[recv] = recv_packets_notarize;
    }
    (reached, recv_counts)
}

fn main() {
    // Parameters (tweak)
    let n: usize = 1000; // number of nodes
    let fraction_stake_online = 0.61; // fraction of stake that is online
    let trials: usize = 5_000; // Monte Carlo trials
    let loss_prob = 0.01; // 1% packet loss
    let exp_lambda = 4.0; // exponential rate (lambda) for stake generation

    // Parallel Monte Carlo over trials
    let results: Vec<(usize, Vec<usize>)> = (0..trials)
        .into_par_iter()
        .map(|seed| {
            // Each job gets its own small RNG
            let mut rng = SmallRng::seed_from_u64(seed as u64 ^ 0x9E3779B97F4A7C15);
            run_single_trial(&mut rng, n, fraction_stake_online, loss_prob, exp_lambda)
        })
        .collect();

    // Aggregate stats
    let mut fraction_reached = Vec::with_capacity(trials);
    let mut mean_recv_counts_per_trial = Vec::with_capacity(trials);

    for (reached, recv_counts) in results {
        let frac = reached as f64 / n as f64;
        fraction_reached.push(frac);

        // Only consider receivers that actually reached threshold when computing mean reception count.
        let reached_count_vec: Vec<f64> = recv_counts
            .into_iter()
            .filter(|&c| c > 0)
            .map(|c| c as f64)
            .collect();

        let mean_recv = if reached_count_vec.is_empty() {
            0.0
        } else {
            let s: f64 = reached_count_vec.iter().sum();
            s / reached_count_vec.len() as f64
        };
        mean_recv_counts_per_trial.push(mean_recv);
    }

    // Summaries
    let overall_frac_mean: f64 =
        fraction_reached.iter().sum::<f64>() / fraction_reached.len() as f64;
    let overall_mean_recv: f64 =
        mean_recv_counts_per_trial.iter().sum::<f64>() / mean_recv_counts_per_trial.len() as f64;

    // percentiles (trial-level) for fraction reached
    let mut frac_data = fraction_reached.clone();
    frac_data.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut frac_stats = Data::new(frac_data);

    let mut mean_recv_data = mean_recv_counts_per_trial.clone();
    mean_recv_data.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut mean_recv_stats = Data::new(mean_recv_data);

    println!("Simulation parameters: N = {n}, trials = {trials}, loss = {loss_prob:.2}",);
    println!("Fraction of receivers that reached threshold (trial distribution):");
    println!("  mean = {overall_frac_mean:.4}",);
    println!("  p50  = {:.4}", frac_stats.percentile(50));
    println!("  p90  = {:.4}", frac_stats.percentile(90));
    println!("  p99  = {:.4}", frac_stats.percentile(99));

    println!(
        "Average number of *received* packets among receivers that reached threshold (per trial):"
    );
    println!("  mean = {overall_mean_recv:.4}",);
    println!("  p50  = {:.4}", mean_recv_stats.percentile(50));
    println!("  p90  = {:.4}", mean_recv_stats.percentile(90));
    println!("  p99  = {:.4}", mean_recv_stats.percentile(99));
}
