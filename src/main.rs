use rand::prelude::*;
use rand::rngs::SmallRng;
use rand_distr::Exp;
use rayon::prelude::*;
use statrs::statistics::{Data, Distribution as _, OrderStatistics as _}; // for percentiles (small helper)

#[derive(Default, Debug)]
struct Results {
    online_nodes: usize,
    actual_stake_online: f64,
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
    // Generate stakes ~ Exp(lambda)
    let exp = Exp::new(exp_lambda).unwrap();
    let mut stakes: Vec<f64> = (0..n).map(|_| exp.sample(rng) * 10000.0).collect();
    let total_stake: f64 = stakes.iter().sum();
    let threshold = 0.6 * total_stake;
    let stake_online = fraction_stake_online * total_stake;

    let online_stake: f64 = {
        // subset of online nodes
        let mut online_stake = 0.0;
        stakes.retain(|&w| {
            online_stake += w;
            online_stake <= stake_online
        });
        stakes.iter().sum()
    };

    let n = stakes.len();
    // ---- PHASE 1: notarize vote broadcast ----
    let mut notaries = Vec::with_capacity(n);
    let mut order = Vec::with_capacity(n);
    order.extend(0..n);

    for rx_index in 0..n {
        order.shuffle(rng);
        // accumulate received stake until threshold
        let mut collected = 0.0;
        for &tx_index in &order {
            if tx_index == rx_index || rng.gen_bool(1.0 - loss_prob) {
                collected += stakes[tx_index];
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
    let mut received_certificate = Vec::with_capacity(n);
    for rx_index in 0..n {
        for &tx_index in &notaries {
            // either I have a certificate or one was sent to me
            if tx_index == rx_index || rng.gen_bool(1.0 - loss_prob) {
                received_certificate.push(rx_index);
                break; // only one needed
            }
        }
    }

    // ---- PHASE 3: finalize vote broadcast ----
    // Nodes that got a certificate send "finalize" to everyone.
    // Receivers collect finalize stake; reaching threshold => finalized.

    let mut finalized = Vec::with_capacity(n);
    for rx_index in 0..n {
        let mut collected = 0.0;
        for &tx_index in &received_certificate {
            if tx_index == rx_index || rng.gen_bool(1.0 - loss_prob) {
                collected += stakes[tx_index];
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
        actual_stake_online: online_stake / total_stake,
        online_nodes: n,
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
    let loss_prob = 0.05; // packet loss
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

    let mut avg_nodes_online = 0.0;
    let mut avg_stake_online = 0.0;
    // Aggregate stats
    let mut notar_fraction_reached = Vec::with_capacity(trials);
    let mut final_directly_fraction_reached = Vec::with_capacity(trials);
    let mut final_fraction_reached = Vec::with_capacity(trials);
    // let mut mean_recv_counts_per_trial = Vec::with_capacity(trials);

    for res in results.iter() {
        avg_nodes_online += res.online_nodes as f64;
        avg_stake_online += res.actual_stake_online as f64;

        notar_fraction_reached.push(res.notar_fraction);
        final_directly_fraction_reached.push(res.finalized_directly_fraction);
        final_fraction_reached.push(res.finalized_fraction);
    }
    avg_nodes_online /= results.len() as f64;
    avg_stake_online /= results.len() as f64;

    let mut notar_fraction_reached = Data::new(notar_fraction_reached);
    let mut final_fraction_reached = Data::new(final_fraction_reached);
    let mut final_directly_fraction_reached = Data::new(final_directly_fraction_reached);

    println!(
        "Simulation parameters: cluster size: {n}, trials: {trials}, packet loss: {loss_prob:.3},
        average nodes online: {avg_nodes_online:3}, average stake online {avg_stake_online:3}",
    );
    println!("Fraction of receivers that reached notarize threshold :");
    println!("  mean  = {:}", notar_fraction_reached.mean().unwrap());
    println!("  median  = {:}", notar_fraction_reached.median());
    println!("  p99  = {:}", notar_fraction_reached.quantile(0.1));
    println!("  p999  = {:}", notar_fraction_reached.quantile(0.001));
    println!("Fraction of receivers that reached finalize threshold via votes:");
    println!(
        "  mean  = {:}",
        final_directly_fraction_reached.mean().unwrap()
    );
    println!("  median  = {:}", final_directly_fraction_reached.median());
    println!(
        "  p99  = {:}",
        final_directly_fraction_reached.quantile(0.1)
    );
    println!(
        "  p999  = {:}",
        final_directly_fraction_reached.quantile(0.001)
    );
    println!("Fraction of receivers that reached finalize threshold via certs or votes:");
    println!("  mean  = {:}", final_fraction_reached.mean().unwrap());
    println!("  p99  = {:}", final_fraction_reached.quantile(0.1));
    println!("  p999  = {:}", final_fraction_reached.quantile(0.001));
    println!(
        "  fraction of trials that did not fully finalize  = {:4}",
        final_fraction_reached.iter().filter(|&v| *v < 1.0).count() as f64 / trials as f64
    );
}
