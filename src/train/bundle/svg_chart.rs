use std::fs;
use std::path::Path;

const WIDTH: f64 = 1600.0;
const PANEL_HEIGHT: f64 = 420.0;
const PADDING: f64 = 60.0;
const POINT_RADIUS: f64 = 2.5;
const BEST_POINT_RADIUS: f64 = 8.0;
const ORACLE_LABEL_X: f64 = 760.0;

pub struct ChartPoint {
    pub epoch: usize,
    pub train_mse: f64,
    pub test_mse: Option<f64>,
    pub profit: Option<f64>,
}

pub fn render_chart(points_vect: &[ChartPoint], oracle_ret: Option<f64>, path: &Path) {
    if points_vect.is_empty() {
        return;
    }

    let mut panels: String = String::new();
    let mut top: f64 = PADDING;

    top += render_metric(
        &mut panels,
        points_vect,
        "train_mse",
        "#1f77b4",
        top,
        |point: &ChartPoint| Some(point.train_mse),
        true,
        None,
    );
    top += render_metric(
        &mut panels,
        points_vect,
        "test_mse",
        "#ff7f0e",
        top,
        |point: &ChartPoint| point.test_mse,
        true,
        None,
    );
    top += render_metric(
        &mut panels,
        points_vect,
        "profit",
        "#2ca02c",
        top,
        |point: &ChartPoint| point.profit,
        false,
        oracle_ret,
    );

    let height: f64 = top + PADDING;
    let svg: String = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{WIDTH}\" height=\"{height}\"><rect width=\"100%\" height=\"100%\" fill=\"white\"/><g font-family=\"monospace\" font-size=\"18\">{panels}</g></svg>"
    );

    fs::write(path, svg).unwrap();
    log::info!("Saved training chart: {}.", path.display());
}

fn render_metric(
    svg: &mut String,
    points_vect: &[ChartPoint],
    title: &str,
    color: &str,
    top: f64,
    value_of: impl Fn(&ChartPoint) -> Option<f64>,
    lower_is_better: bool,
    oracle: Option<f64>,
) -> f64 {
    let values_vect: Vec<f64> = points_vect
        .iter()
        .filter_map(|point| value_of(point))
        .collect();

    if values_vect.is_empty() {
        return 0.0;
    }

    // Data range is for the labels. The scale adds the oracle line.
    let data_min: f64 = values_vect.iter().cloned().fold(f64::INFINITY, f64::min);
    let data_max: f64 = values_vect
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut scale_vect: Vec<f64> = values_vect.clone();

    if let Some(oracle_value) = oracle {
        scale_vect.push(oracle_value);
    }

    let min_value: f64 = scale_vect.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_value: f64 = scale_vect
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let span: f64 = (max_value - min_value).max(f64::EPSILON);
    let max_epoch: f64 = points_vect.last().unwrap().epoch as f64;

    let mut best_epoch: usize = 0;
    let mut best_value: f64 = if lower_is_better {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    };
    let mut line_points: String = String::new();
    let mut circles: String = String::new();
    let mut best_marker: String = String::new();
    for point in points_vect {
        let value: f64 = match value_of(point) {
            Some(value) => value,
            None => continue,
        };
        let x: f64 = x_of(point.epoch as f64, max_epoch);
        let y: f64 = y_of(value, min_value, span, top);

        line_points.push_str(&format!("{x:.1},{y:.1} "));
        circles.push_str(&format!(
            "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{POINT_RADIUS}\" fill=\"{color}\"/>"
        ));

        let is_better: bool = if lower_is_better {
            value < best_value
        } else {
            value > best_value
        };

        if is_better {
            best_value = value;
            best_epoch = point.epoch;
            best_marker = format!(
                "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{BEST_POINT_RADIUS}\" fill=\"none\" stroke=\"black\" stroke-width=\"3\"/>"
            );
        }
    }

    svg.push_str(&format!(
        "<text x=\"{PADDING}\" y=\"{}\" fill=\"{color}\">{title}</text>",
        top + 20.0
    ));
    svg.push_str(&format!(
        "<text x=\"{PADDING}\" y=\"{}\" fill=\"black\">min={data_min:.6} max={data_max:.6} best={best_value:.6} at epoch {best_epoch}</text>",
        top + 45.0
    ));

    if let Some(oracle_value) = oracle {
        let oracle_y: f64 = y_of(oracle_value, min_value, span, top);
        svg.push_str(&format!(
            "<text x=\"{}\" y=\"{}\" fill=\"black\">oracle={oracle_value:.6}</text>",
            ORACLE_LABEL_X,
            top + 45.0
        ));
        svg.push_str(&format!(
            "<line x1=\"{PADDING}\" y1=\"{oracle_y:.1}\" x2=\"{}\" y2=\"{oracle_y:.1}\" stroke=\"black\" stroke-dasharray=\"8 6\"/>",
            WIDTH - PADDING
        ));
    }

    svg.push_str(&format!(
        "<rect x=\"{PADDING}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"black\"/>",
        top + PADDING,
        WIDTH - 2.0 * PADDING,
        PANEL_HEIGHT - 2.0 * PADDING
    ));
    svg.push_str(&format!(
        "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.5\" points=\"{line_points}\"/>"
    ));
    svg.push_str(&circles);
    svg.push_str(&best_marker);

    PANEL_HEIGHT
}

fn x_of(epoch: f64, max_epoch: f64) -> f64 {
    PADDING + (epoch - 1.0) / (max_epoch - 1.0).max(1.0) * (WIDTH - 2.0 * PADDING)
}

fn y_of(value: f64, min_value: f64, span: f64, top: f64) -> f64 {
    let inner_height: f64 = PANEL_HEIGHT - 2.0 * PADDING;
    top + PADDING + (1.0 - (value - min_value) / span) * inner_height
}
