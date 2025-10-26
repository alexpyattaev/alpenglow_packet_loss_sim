use rand::prelude::*;
use rand::rngs::SmallRng;
use rand_distr::Exp;
use rayon::prelude::*;
use statrs::statistics::{Data, OrderStatistics as _}; // for percentiles (small helper)

#[derive(Default, Debug)]
struct Results {
    notar_fraction: f64,
    finalized_directly_fraction: f64,
    finalized_fraction: f64,
}

/// We explicitly do not model slow finalize since
/// we assume >20% of nodes will be offline
fn run_single_trial<R: Rng + ?Sized>(
    rng: &mut R,
    n: usize,
    fraction_stake_online: f64,
    loss_prob: f64,
    exp_lambda: f64,
) -> Results {
    // Generate weights ~ Exp(lambda)
    let exp = Exp::new(exp_lambda).unwrap();
    let mut weights: Vec<f64> = (0..n).map(|_| exp.sample(rng) * 10000.0).collect();
    let total_weight: f64 = weights.iter().sum();
    let threshold = 0.6 * total_weight;
    let stake_online = fraction_stake_online * total_weight;

    {
        // subset of online nodes
        let mut online_weight = 0.0;
        weights.retain(|&w| {
            online_weight += w;
            online_weight <= stake_online
        });
    }
    let n = weights.len();
    // ---- PHASE 1: notarize vote broadcast ----
    let mut notaries = Vec::with_capacity(n);
    let mut order = Vec::with_capacity(n - 1);

    for rx_index in 0..n {
        order.clear();
        order.extend((0..n).filter(|&i| i != rx_index));
        order.shuffle(rng);

        // accumulate received weight until threshold
        let mut collected = 0.0;
        for &sender in &order {
            if rng.gen_bool(1.0 - loss_prob) {
                collected += weights[sender];
                if collected >= threshold {
                    notaries.push(rx_index);
                    break;
                }
            }
        }
    }

    if notaries.is_empty() {
        return Results::default();
    }

    // ---- PHASE 2: notar certificate broadcast ----
    // Each node that receives at least one certificate proceeds to send finalize packets.
    let mut received_certificate = Vec::with_capacity(n);
    for rx_index in 0..n {
        for &sender in &notaries {
            // either I have a certificate or one was sent to me
            if sender == rx_index || rng.gen_bool(1.0 - loss_prob) {
                received_certificate.push(rx_index);
                break; // only one needed
            }
        }
    }

    // ---- PHASE 3: finalize vote broadcast ----
    // Nodes that got a certificate send "finalize" to everyone.
    // Receivers collect finalize weights; reaching threshold => finalized.

    let mut finalized = Vec::with_capacity(n);
    for rx_index in 0..n {
        let mut collected = 0.0;
        for &tx_index in &received_certificate {
            if tx_index == rx_index {
                continue;
            }
            if rng.gen_bool(1.0 - loss_prob) {
                collected += weights[tx_index];
                if collected >= threshold {
                    finalized.push(rx_index);
                    break;
                }
            }
        }
    }
    // ---- PHASE 4: finalize certificate broadcast ----
    // Each node that receives at least one certificate has finalized the block
    received_certificate.clear();
    for rx_index in 0..n {
        for &sender in &finalized {
            if sender == rx_index || rng.gen_bool(1.0 - loss_prob) {
                received_certificate.push(rx_index);
                break; // only one needed
            }
        }
    }
    Results {
        notar_fraction: notaries.len() as f64 / n as f64,
        finalized_directly_fraction: finalized.len() as f64 / n as f64,
        finalized_fraction: received_certificate.len() as f64 / n as f64,
    }
}

fn main() {
    // Parameters (tweak)
    let n: usize = 1000; // number of nodes
    let fraction_stake_online = 0.62; // fraction of stake that is online
    let trials: usize = 1_000_000; // Monte Carlo trials
    let loss_prob = 0.05; // 1% packet loss
    let exp_lambda = 4.0; // exponential rate (lambda) for stake generation

    // Parallel Monte Carlo over trials
    let results: Vec<_> = (0..trials)
        .into_par_iter()
        .map(|seed| {
            // Each job gets its own small RNG
            let mut rng = SmallRng::seed_from_u64(seed as u64 ^ 0x9E3779B97F4A7C15);
            run_single_trial(&mut rng, n, fraction_stake_online, loss_prob, exp_lambda)
        })
        .collect();

    // Aggregate stats
    let mut notar_fraction_reached = Vec::with_capacity(trials);
    let mut final_fraction_reached = Vec::with_capacity(trials);
    // let mut mean_recv_counts_per_trial = Vec::with_capacity(trials);

    for res in results {
        notar_fraction_reached.push(res.notar_fraction);
        final_fraction_reached.push(res.finalized_fraction);
        // // Only consider receivers that actually reached threshold when computing mean reception count.
        // let reached_count_vec: Vec<f64> = recv_counts
        //     .into_iter()
        //     .filter(|&c| c > 0)
        //     .map(|c| c as f64)
        //     .collect();

        // let mean_recv = if reached_count_vec.is_empty() {
        //     0.0
        // } else {
        //     let s: f64 = reached_count_vec.iter().sum();
        //     s / reached_count_vec.len() as f64
        // };
        // mean_recv_counts_per_trial.push(mean_recv);
    }

    // // Summaries
    // let overall_frac_mean: f64 =
    //     fraction_reached.iter().sum::<f64>() / fraction_reached.len() as f64;
    // let overall_mean_recv: f64 =
    //     mean_recv_counts_per_trial.iter().sum::<f64>() / mean_recv_counts_per_trial.len() as f64;

    // percentiles (trial-level) for fraction reached
    notar_fraction_reached.sort_by(|a, b| a.partial_cmp(b).unwrap());
    final_fraction_reached.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut notar_frac_stats = Data::new(notar_fraction_reached);
    let mut final_frac_stats = Data::new(final_fraction_reached);

    // let mut mean_recv_data = mean_recv_counts_per_trial.clone();
    // mean_recv_data.sort_by(|a, b| a.partial_cmp(b).unwrap());
    // let mut mean_recv_stats = Data::new(mean_recv_data);

    println!("Simulation parameters: N = {n}, trials = {trials}, loss = {loss_prob:.2}",);
    println!("Fraction of receivers that reached notarize threshold :");
    println!("  p999  = {:}", notar_frac_stats.quantile(0.999));
    println!("  p99999  = {:}", notar_frac_stats.quantile(0.99999));
    println!("Fraction of receivers that reached finalize threshold :");
    println!("  p999  = {:}", final_frac_stats.quantile(0.999));
    println!("  p99999  = {:}", final_frac_stats.quantile(0.99999));

    // println!(
    //     "Average number of *received* packets among receivers that reached threshold (per trial):"
    // );
    // println!("  mean = {overall_mean_recv:.4}",);
    // println!("  p50  = {:.4}", mean_recv_stats.percentile(50));
    // println!("  p90  = {:.4}", mean_recv_stats.percentile(90));
    // println!("  p99  = {:.4}", mean_recv_stats.percentile(99));
}
