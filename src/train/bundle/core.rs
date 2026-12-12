use std::fs;
use std::path::Path;
use std::path::PathBuf;

use chrono::Local;
use serde::Serialize;
use tch::nn;

use crate::train::config_prov::TrainConfig;

#[derive(Debug, Serialize)]
struct MetricStats {
    initial: f64,
    best: f64,
    best_epoch: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    oracle: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Stats {
    start: String,
    #[serde(rename = "final")]
    final_date: String,
    train_mse: Option<MetricStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    test_mse: Option<MetricStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    profit: Option<MetricStats>,
}

pub fn create_bundle(config_name: &str) -> PathBuf {
    let date_str: String = Local::now().format("%Y%m%d_%H%M%S").to_string();
    let bundle_dir: PathBuf = Path::new("checkpoint").join(format!("{config_name}_{date_str}"));

    fs::create_dir_all(&bundle_dir).unwrap();

    log::info!(
        "Created checkpoint bundle folder: {}.",
        bundle_dir.display()
    );

    bundle_dir
}

pub fn update_latest_link(bundle_dir: &Path) {
    let link_path: PathBuf = Path::new("checkpoint").join("latest");
    let folder_name: &str = bundle_dir.file_name().unwrap().to_str().unwrap();

    let _ = fs::remove_file(&link_path);
    std::os::unix::fs::symlink(folder_name, &link_path).unwrap();

    log::info!("Updated latest checkpoint link: {}.", link_path.display());
}

pub fn create_stats(config: &TrainConfig) -> Stats {
    Stats {
        start: config.training.training_data.train_start.clone(),
        final_date: config.training.training_data.train_end.clone(),
        train_mse: None,
        test_mse: None,
        profit: None,
    }
}

pub fn update_stats(
    stats: &mut Stats,
    epoch: usize,
    train_mse: f64,
    test_mse: Option<f64>,
    profit: Option<f64>,
    oracle_ret: f64,
) {
    update_metric(&mut stats.train_mse, epoch, train_mse, true, None);

    if let Some(value) = test_mse {
        update_metric(&mut stats.test_mse, epoch, value, true, None);
    }

    if let Some(value) = profit {
        update_metric(&mut stats.profit, epoch, value, false, Some(oracle_ret));
    }
}

fn update_metric(
    metric: &mut Option<MetricStats>,
    epoch: usize,
    value: f64,
    lower_is_better: bool,
    oracle: Option<f64>,
) {
    let metric: &mut MetricStats = match metric {
        Some(metric) => metric,
        None => {
            *metric = Some(MetricStats {
                initial: value,
                best: value,
                best_epoch: epoch,
                oracle,
            });
            return;
        }
    };
    let is_better: bool = if lower_is_better {
        value < metric.best
    } else {
        value > metric.best
    };

    if is_better {
        metric.best = value;
        metric.best_epoch = epoch;
    }
}

pub fn save_stats(bundle_dir: &Path, config_name: &str, stats: &Stats) {
    let data_yaml: String = fs::read_to_string("src/data/config/data.yaml").unwrap();
    let model_yaml: String =
        fs::read_to_string(format!("src/train/config/{config_name}.yaml")).unwrap();
    let stats_yaml: String = serde_saphyr::to_string(stats).unwrap();
    let output_yaml: String = format!(
        "data:\n{}\nmodel:\n{}\nstats:\n{}",
        indent(&data_yaml),
        indent(&model_yaml),
        indent(&stats_yaml)
    );

    fs::write(bundle_dir.join("output.yaml.tmp"), output_yaml).unwrap();
    fs::rename(
        bundle_dir.join("output.yaml.tmp"),
        bundle_dir.join("output.yaml"),
    )
    .unwrap();
}

pub fn save_best(
    bundle_dir: &Path,
    best_profit: &mut f64,
    vs: &nn::VarStore,
    epoch: usize,
    mse: f64,
    test_mse: Option<f64>,
    profit: f64,
) {
    if profit <= *best_profit {
        return;
    }

    let model_tmp_path: PathBuf = bundle_dir.join("model.pt.tmp.safetensors");

    vs.save(&model_tmp_path).unwrap();
    fs::rename(&model_tmp_path, bundle_dir.join("model.pt")).unwrap();

    *best_profit = profit;
    log::info!(
        "Saved best model at epoch {epoch}: profit={profit:.4}%; mse={mse:.8}; test_mse={test_mse:?}."
    );
}

fn indent(yaml: &str) -> String {
    yaml.lines()
        .map(|line| format!("  {line}"))
        .collect::<Vec<String>>()
        .join("\n")
}
