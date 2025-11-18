use ndarray::ArrayView1;
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;

/// Rust version of your math loop:
/// result += tanh(x) * sqrt(x + 1)
#[pyfunction]
fn rust_loop(py_array: PyReadonlyArray1<f64>) -> PyResult<f64> {
    let array: ArrayView1<f64> = py_array.as_array();

    let mut sum = 0.0;

    for &x in array.iter() {
        sum += x.tanh() * (x + 1.0).sqrt();
    }

    Ok(sum)
}

/// Required to expose the module to Python.
#[pymodule]
fn fastmath(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_loop, m)?)?;
    Ok(())
}
