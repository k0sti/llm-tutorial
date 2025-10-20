use ndarray::{Array1, Array2, Axis};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use rand::Rng;

/// Linear (fully connected) layer
#[derive(Clone)]
pub struct Linear {
    pub weights: Array2<f32>,
    pub bias: Array1<f32>,
}

impl Linear {
    pub fn new(in_features: usize, out_features: usize) -> Self {
        let scale = (2.0 / in_features as f32).sqrt();
        let weights = Array2::random((in_features, out_features), Uniform::new(-scale, scale));
        let bias = Array1::zeros(out_features);

        Self { weights, bias }
    }

    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        input.dot(&self.weights) + &self.bias
    }
}

/// Layer normalization
#[derive(Clone)]
pub struct LayerNorm {
    pub gamma: Array1<f32>,
    pub beta: Array1<f32>,
    eps: f32,
}

impl LayerNorm {
    pub fn new(features: usize) -> Self {
        Self {
            gamma: Array1::ones(features),
            beta: Array1::zeros(features),
            eps: 1e-5,
        }
    }

    pub fn forward(&self, input: &Array2<f32>) -> Array2<f32> {
        let mut output = Array2::zeros(input.raw_dim());

        for (i, mut row) in output.axis_iter_mut(Axis(0)).enumerate() {
            let input_row = input.row(i);
            let mean = input_row.mean().unwrap();
            let variance = input_row.mapv(|x| (x - mean).powi(2)).mean().unwrap();
            let std = (variance + self.eps).sqrt();

            for (j, val) in row.iter_mut().enumerate() {
                *val = self.gamma[j] * (input_row[j] - mean) / std + self.beta[j];
            }
        }

        output
    }
}

/// GELU activation function
pub fn gelu(x: &Array2<f32>) -> Array2<f32> {
    x.mapv(|val| {
        0.5 * val * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (val + 0.044715 * val.powi(3))).tanh())
    })
}

/// Softmax function (along last axis)
pub fn softmax(x: &Array2<f32>) -> Array2<f32> {
    let mut output = Array2::zeros(x.raw_dim());

    for (i, mut row) in output.axis_iter_mut(Axis(0)).enumerate() {
        let input_row = x.row(i);
        let max = input_row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_vals: Array1<f32> = input_row.mapv(|v| (v - max).exp());
        let sum: f32 = exp_vals.sum();

        for (j, val) in row.iter_mut().enumerate() {
            *val = exp_vals[j] / sum;
        }
    }

    output
}

/// Dropout layer
#[derive(Clone)]
pub struct Dropout {
    pub p: f32,
}

impl Dropout {
    pub fn new(p: f32) -> Self {
        Self { p }
    }

    pub fn forward(&self, input: &Array2<f32>, training: bool) -> Array2<f32> {
        if !training || self.p == 0.0 {
            return input.clone();
        }

        let mut rng = rand::thread_rng();
        let scale = 1.0 / (1.0 - self.p);

        input.mapv(|x| {
            if rng.r#gen::<f32>() < self.p {
                0.0
            } else {
                x * scale
            }
        })
    }
}
