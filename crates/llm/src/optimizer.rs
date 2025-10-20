use ndarray::{Array1, Array2};
use std::collections::HashMap;

/// Adam optimizer state
#[derive(Clone)]
pub struct AdamOptimizer {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub t: usize,

    // First moment estimates
    m_weights: HashMap<String, Array2<f32>>,
    m_bias: HashMap<String, Array1<f32>>,

    // Second moment estimates
    v_weights: HashMap<String, Array2<f32>>,
    v_bias: HashMap<String, Array1<f32>>,
}

impl AdamOptimizer {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            t: 0,
            m_weights: HashMap::new(),
            m_bias: HashMap::new(),
            v_weights: HashMap::new(),
            v_bias: HashMap::new(),
        }
    }

    pub fn step(&mut self) {
        self.t += 1;
    }

    /// Update weights using Adam algorithm
    pub fn update_weights(
        &mut self,
        name: &str,
        weights: &mut Array2<f32>,
        grad: &Array2<f32>,
    ) {
        let shape = weights.raw_dim();

        // Initialize moments if needed
        if !self.m_weights.contains_key(name) {
            self.m_weights.insert(name.to_string(), Array2::zeros(shape));
            self.v_weights.insert(name.to_string(), Array2::zeros(shape));
        }

        let m = self.m_weights.get_mut(name).unwrap();
        let v = self.v_weights.get_mut(name).unwrap();

        // Update biased first moment estimate
        *m = &*m * self.beta1 + grad * (1.0 - self.beta1);

        // Update biased second raw moment estimate
        *v = &*v * self.beta2 + &grad.mapv(|x| x * x) * (1.0 - self.beta2);

        // Compute bias-corrected moments
        let m_hat = m.mapv(|x| x / (1.0 - self.beta1.powi(self.t as i32)));
        let v_hat = v.mapv(|x| x / (1.0 - self.beta2.powi(self.t as i32)));

        // Update parameters
        // θ = θ - α * m̂ / (√v̂ + ε)
        let update = &m_hat * self.learning_rate / &v_hat.mapv(|v_val| v_val.sqrt() + self.epsilon);
        *weights = &*weights - &update;
    }

    /// Update bias using Adam algorithm
    pub fn update_bias(
        &mut self,
        name: &str,
        bias: &mut Array1<f32>,
        grad: &Array1<f32>,
    ) {
        let shape = bias.raw_dim();

        // Initialize moments if needed
        if !self.m_bias.contains_key(name) {
            self.m_bias.insert(name.to_string(), Array1::zeros(shape));
            self.v_bias.insert(name.to_string(), Array1::zeros(shape));
        }

        let m = self.m_bias.get_mut(name).unwrap();
        let v = self.v_bias.get_mut(name).unwrap();

        // Update biased first moment estimate
        *m = &*m * self.beta1 + grad * (1.0 - self.beta1);

        // Update biased second raw moment estimate
        *v = &*v * self.beta2 + &grad.mapv(|x| x * x) * (1.0 - self.beta2);

        // Compute bias-corrected moments
        let m_hat = m.mapv(|x| x / (1.0 - self.beta1.powi(self.t as i32)));
        let v_hat = v.mapv(|x| x / (1.0 - self.beta2.powi(self.t as i32)));

        // Update parameters
        // θ = θ - α * m̂ / (√v̂ + ε)
        let update = &m_hat * self.learning_rate / &v_hat.mapv(|v_val| v_val.sqrt() + self.epsilon);
        *bias = &*bias - &update;
    }
}
