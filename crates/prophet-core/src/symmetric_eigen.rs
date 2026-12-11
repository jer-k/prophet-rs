// SPDX-License-Identifier: MPL-2.0
//! Symmetric spectral decomposition for the Stan Newton direction.
//!
//! Adapted from Eigen 3.4.0 (MPL-2.0): Tridiagonalization.h, Householder.h,
//! HouseholderSequence.h, SelfadjointMatrixVector.h, SelfadjointRank2Update.h,
//! SelfAdjointEigenSolver.h and Jacobi.h. Eigen copyrights include Gael
//! Guennebaud (2008-2010), Jitse Niesen (2010) and Benoit Jacob (2009-2010).
//! Modified for bounded, real-valued Rust with the reference double-packet
//! reductions used on all platforms.
//! This Source Code Form is subject to the terms of the Mozilla Public License,
//! v. 2.0. See third-party/eigen-license.txt or <https://mozilla.org/MPL/2.0/>.

use nalgebra::{DMatrix, DVector};

#[cfg(test)]
mod reference;

use crate::stan::optimizer::NewtonError;
use crate::stan::reductions::{matrix_row_sum, sum};

pub(crate) fn decompose(
  mut matrix: DMatrix<f64>,
  max_iterations: usize,
) -> Result<(DMatrix<f64>, DVector<f64>), NewtonError> {
  let dimension = matrix.nrows();
  let scale = matrix.iter().map(|value| value.abs()).fold(0.0, f64::max);

  if scale != 0.0 {
    matrix /= scale;
  }

  let (mut vectors, mut diagonal, mut off_diagonal) = tridiagonalize(matrix);
  let mut start = 0;
  let mut end = dimension - 1;
  let mut iterations = 0;

  while end > 0 {
    for column in start..end {
      let scaled = off_diagonal[column] / f64::EPSILON;
      if off_diagonal[column].abs() < f64::MIN_POSITIVE
        || scaled * scaled <= diagonal[column].abs() + diagonal[column + 1].abs()
      {
        off_diagonal[column] = 0.0;
      }
    }
    while end > 0 && off_diagonal[end - 1] == 0.0 {
      end -= 1;
    }
    if end == 0 {
      break;
    }
    if iterations == max_iterations {
      return Err(NewtonError::CurvatureFailure);
    }
    iterations += 1;
    start = end - 1;
    while start > 0 && off_diagonal[start - 1] != 0.0 {
      start -= 1;
    }

    let gap = (diagonal[end - 1] - diagonal[end]) * 0.5;
    let b = off_diagonal[end - 1];
    let mut shift = diagonal[end];
    if gap == 0.0 {
      shift -= b.abs();
    } else if b != 0.0 {
      let square = b * b;
      // Eigen's numext::hypot uses scaled sqrt, not host-libm hypot.
      let maximum = gap.abs().max(b.abs());
      let ratio = gap.abs().min(b.abs()) / maximum;
      let hypotenuse = maximum * (1.0 + ratio * ratio).sqrt();
      let denominator = gap + if gap > 0.0 { hypotenuse } else { -hypotenuse };
      shift -= if square == 0.0 {
        b / (denominator / b)
      } else {
        square / denominator
      };
    }
    let mut x = diagonal[start] - shift;
    let mut z = off_diagonal[start];

    for column in start..end {
      if z == 0.0 {
        break;
      }
      let (cosine, sine) = givens(x, z);
      let a = diagonal[column];
      let d = diagonal[column + 1];
      let b = off_diagonal[column];
      let first = sine * a + cosine * b;
      let second = sine * b + cosine * d;
      diagonal[column] = cosine * (cosine * a - sine * b) - sine * (cosine * b - sine * d);
      diagonal[column + 1] = sine * first + cosine * second;
      off_diagonal[column] = cosine * first - sine * second;
      if column > start {
        off_diagonal[column - 1] = cosine * off_diagonal[column - 1] - sine * z;
      }
      x = off_diagonal[column];
      if column < end - 1 {
        z = -sine * off_diagonal[column + 1];
        off_diagonal[column + 1] *= cosine;
      }
      rotate_columns(&mut vectors, column, cosine, -sine);
    }
  }

  diagonal *= scale;

  if vectors
    .iter()
    .chain(diagonal.iter())
    .any(|value| !value.is_finite())
  {
    return Err(NewtonError::NonFiniteResult);
  }

  // Eigen's SelfAdjointEigenSolver returns ascending eigenpairs. Preserve that
  // ordering before the spectral projection: its floating reduction order is
  // observable in tightly coupled Newton trajectories.
  for column in 0..dimension {
    let mut minimum = column;

    for candidate in column + 1..dimension {
      if diagonal[candidate] < diagonal[minimum] {
        minimum = candidate;
      }
    }

    if minimum != column {
      diagonal.swap_rows(column, minimum);
      vectors.swap_columns(column, minimum);
    }
  }

  Ok((vectors, diagonal))
}

// Eigen stores each reflector below the subdiagonal, using an implicit
// leading one and a separate coefficient. Normalizing the whole reflector
// as a unit vector changes the Hessian's rounded spectral action.
fn tridiagonalize(mut matrix: DMatrix<f64>) -> (DMatrix<f64>, DVector<f64>, DVector<f64>) {
  let n = matrix.nrows();
  let mut off_diagonal = DVector::zeros(n - 1);
  let mut taus = vec![0.0; n - 1];
  let mut work = vec![0.0; n - 1];

  for step in 0..n - 1 {
    let start = step + 1;
    let size = n - start;
    let axis = &mut matrix.as_mut_slice()[step * n + start..(step + 1) * n];
    let c0 = axis[0];
    let tail_norm = sum(size - 1, |i| axis[i + 1] * axis[i + 1]);
    let beta;
    let tau;

    if tail_norm <= f64::MIN_POSITIVE {
      beta = c0;
      tau = 0.0;
      axis[1..].fill(0.0);
    } else {
      beta = (c0 * c0 + tail_norm).sqrt() * if c0 >= 0.0 { -1.0 } else { 1.0 };
      tau = (beta - c0) / beta;

      for value in &mut axis[1..] {
        *value /= c0 - beta;
      }
    }

    axis[0] = 1.0;
    off_diagonal[step] = beta;
    taus[step] = tau;

    let columns = &mut matrix.as_mut_slice()[step * n..];
    let (axis, tail) = columns.split_at_mut(n);
    let axis = &axis[start..];
    let work = &mut work[..size];
    work.fill(0.0);

    // Eigen's lower-triangle multiply visits pairs of columns first and
    // finishes the last eight or nine individually. Its result view starts at
    // tau[step], so odd steps peel one scalar row before the two-double lanes.
    let bound = size.saturating_sub(8) & !1;

    for j in (0..bound).step_by(2) {
      let a0 = &tail[j * n + start..][..size];
      let a1 = &tail[(j + 1) * n + start..][..size];
      let t0 = tau * axis[j];
      let t1 = tau * axis[j + 1];
      let mut t2 = a0[j + 1] * axis[j + 1];
      let mut t3 = 0.0;
      let mut lanes = [(0.0, 0.0); 2];

      work[j] += a0[j] * t0;
      work[j + 1] += a1[j + 1] * t1;
      work[j + 1] += a0[j + 1] * t0;

      let aligned_start = j + 2 + (step & 1);
      let aligned_end = aligned_start + (size - aligned_start) / 2 * 2;

      for i in j + 2..aligned_start {
        work[i] += a0[i] * t0 + a1[i] * t1;
        t2 += a0[i] * axis[i];
        t3 += a1[i] * axis[i];
      }

      for i in (aligned_start..aligned_end).step_by(2) {
        for (lane, (first, second)) in lanes.iter_mut().enumerate() {
          let row = i + lane;
          work[row] = a0[row] * t0 + (a1[row] * t1 + work[row]);
          *first += a0[row] * axis[row];
          *second += a1[row] * axis[row];
        }
      }

      for i in aligned_end..size {
        work[i] += a0[i] * t0 + a1[i] * t1;
        t2 += a0[i] * axis[i];
        t3 += a1[i] * axis[i];
      }

      work[j] += tau * (t2 + (lanes[0].0 + lanes[1].0));
      work[j + 1] += tau * (t3 + (lanes[0].1 + lanes[1].1));
    }

    for j in bound..size {
      let a = &tail[j * n + start..][..size];
      let t1 = tau * axis[j];
      let mut t2 = 0.0;
      work[j] += a[j] * t1;

      for i in j + 1..size {
        work[i] += a[i] * t1;
        t2 += a[i] * axis[i];
      }

      work[j] += tau * t2;
    }

    // The similarity transform applies one rounded rank-two update.
    let correction = (tau * -0.5) * sum(size, |i| work[i] * axis[i]);

    for i in 0..size {
      work[i] += correction * axis[i];
    }

    for j in 0..size {
      let column = &mut tail[j * n + start..][..size];

      for i in j..size {
        column[i] += (-axis[j]) * work[i] + (-work[j]) * axis[i];
      }
    }
  }

  let diagonal = matrix.diagonal();

  // Apply the stored reflectors in reverse order to form Q.
  let mut vectors = DMatrix::identity(n, n);

  for step in (0..n - 1).rev() {
    let tau = taus[step];

    if tau == 0.0 {
      continue;
    }

    let start = step + 1;
    let axis = matrix.column(step);
    let axis = &axis.as_slice()[start..];

    // Work on the contiguous portion of each column. Repeated dynamic matrix
    // indexing here dominates large Newton fits in unoptimized builds.
    for column in vectors.as_mut_slice().chunks_exact_mut(n).skip(start) {
      let column = &mut column[start..];
      let projection = matrix_row_sum(axis.len() - 1, |i| axis[i + 1] * column[i + 1]);
      let effect = projection + column[0];
      column[0] -= tau * effect;

      for (value, &coefficient) in column[1..].iter_mut().zip(&axis[1..]) {
        *value -= (tau * coefficient) * effect;
      }
    }
  }

  (vectors, diagonal, off_diagonal)
}

fn givens(p: f64, q: f64) -> (f64, f64) {
  if q == 0.0 {
    return (if p < 0.0 { -1.0 } else { 1.0 }, 0.0);
  }
  if p == 0.0 {
    return (0.0, if q < 0.0 { 1.0 } else { -1.0 });
  }
  if p.abs() > q.abs() {
    let t = q / p;
    let u = (1.0 + t * t).sqrt().copysign(p);
    let cosine = 1.0 / u;
    (cosine, -t * cosine)
  } else {
    let t = p / q;
    let u = (1.0 + t * t).sqrt().copysign(q);
    let sine = -1.0 / u;
    (-t * sine, sine)
  }
}

fn rotate_columns(vectors: &mut DMatrix<f64>, column: usize, cosine: f64, sine: f64) {
  let dimension = vectors.nrows();
  let (left, right) = vectors
    .as_mut_slice()
    .split_at_mut((column + 1) * dimension);
  let first = &mut left[column * dimension..];
  let second = &mut right[..dimension];

  for (x, y) in first.iter_mut().zip(second) {
    let previous_x = *x;
    let previous_y = *y;
    *x = cosine * previous_x + sine * previous_y;
    *y = -sine * previous_x + cosine * previous_y;
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn assert_eigen_decomposition(matrix: DMatrix<f64>) {
    let budget = 30 * matrix.nrows();
    // The independent solver checks eigenvalues. Repeated eigenvalues can use a different basis.
    let (_, expected_values) = reference::decompose(matrix.clone(), budget).unwrap();
    let (vectors, values) = decompose(matrix.clone(), budget).unwrap();
    let scale = matrix.amax();

    for (actual, expected) in values.iter().zip(&expected_values) {
      assert!((actual - expected).abs() <= 1e-11 * scale);
    }

    let reconstructed = &vectors * DMatrix::from_diagonal(&values) * vectors.transpose();
    assert!((reconstructed - matrix).amax() <= 1e-11 * scale);
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn eigenpairs_reconstruct_input() {
    for dimension in [1, 2, 3, 5, 17, 29, 64] {
      let matrix = DMatrix::from_fn(dimension, dimension, |row, column| {
        let low = row.min(column);
        let high = row.max(column);
        ((low * 17 + high * 31 + 1) as f64).sin() * 1e-6
      });
      assert_eigen_decomposition(matrix);
      assert_eigen_decomposition(DMatrix::identity(dimension, dimension));
      assert_eigen_decomposition(DMatrix::zeros(dimension, dimension));
    }
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn large_fourier_hessian_eigenpairs_reconstruct_input() {
    use crate::fourier::{FourierSeasonality, make_fourier_features};
    use crate::map_objective::{StanFlatObjective, StanLinearObjective};
    use crate::mixed_map::ComponentMode;
    use crate::stan::linear_optimizer::StanMapObjective;
    use crate::stan::optimizer::finite_difference_hessian;

    let target = [1.0 / 3.0, 2.0 / 3.0, 0.5, 1.0];
    let timestamps = [0.0, 86_400_000.0, 172_800_000.0, 259_200_000.0];

    for order in [128, 256] {
      let features = make_fourier_features(
        &timestamps,
        &[FourierSeasonality {
          period_days: 7.0,
          fourier_order: order,
        }],
      )
      .unwrap();
      let columns = 2 * order;
      let priors = vec![10.0; columns];
      let modes = vec![ComponentMode::Additive; columns];
      let mut flat_design = Vec::new();
      let mut linear_design = Vec::new();

      for row in 0..4 {
        let time = row as f64 / 3.0;
        let values = &features.values()[row * columns..(row + 1) * columns];
        flat_design.extend_from_slice(&[1.0, 0.0]);
        flat_design.extend_from_slice(values);
        linear_design.extend_from_slice(&[
          1.0,
          time,
          (time - 1.0 / 3.0).max(0.0),
          (time - 2.0 / 3.0).max(0.0),
        ]);
        linear_design.extend_from_slice(values);
      }

      let flat = StanFlatObjective::new(&flat_design, &target, 0, &priors, &modes, 0.05).unwrap();
      let initial = flat.initial_parameters();
      let hessian = finite_difference_hessian(&initial, &|point| flat.evaluate(point)).unwrap();
      assert_eigen_decomposition(DMatrix::from_row_slice(
        initial.len(),
        initial.len(),
        &hessian,
      ));

      let linear = StanLinearObjective::new(
        &linear_design,
        &target,
        &[1.0 / 3.0, 2.0 / 3.0],
        &priors,
        &modes,
        0.05,
      )
      .unwrap();
      let initial = linear.initial_parameters();
      let hessian = finite_difference_hessian(&initial, &|point| linear.evaluate(point)).unwrap();
      assert_eigen_decomposition(DMatrix::from_row_slice(
        initial.len(),
        initial.len(),
        &hessian,
      ));
    }
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn preserves_orthogonality_and_reconstructs_unequal_and_repeated_curvature() {
    for dimension in [1, 2, 5, 29] {
      let mut basis = DMatrix::identity(dimension, dimension);

      for column in 0..dimension.saturating_sub(1) {
        let (sine, cosine) = (0.31 * (column + 1) as f64).sin_cos();
        rotate_columns(&mut basis, column, cosine, sine);
      }

      let values = DVector::from_iterator(
        dimension,
        (0..dimension).map(|column| {
          if column % 3 == 0 {
            -0.023333533333
          } else {
            1e-6
          }
        }),
      );
      let matrix = &basis * DMatrix::from_diagonal(&values) * basis.transpose();
      let (vectors, diagonal) = decompose(matrix.clone(), 30 * dimension).unwrap();
      assert!(
        diagonal
          .as_slice()
          .windows(2)
          .all(|pair| pair[0] <= pair[1])
      );

      let reconstructed = &vectors * DMatrix::from_diagonal(&diagonal) * vectors.transpose();
      let orthogonal = vectors.transpose() * vectors;

      for row in 0..dimension {
        for column in 0..dimension {
          assert!((reconstructed[(row, column)] - matrix[(row, column)]).abs() < 1e-12);
          let expected = if row == column { 1.0 } else { 0.0 };
          assert!((orthogonal[(row, column)] - expected).abs() < 1e-12);
        }
      }
    }
  }

  #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
  #[cfg_attr(not(target_arch = "wasm32"), test)]
  fn returns_a_typed_curvature_failure_at_its_numerical_work_limit() {
    let matrix = DMatrix::from_row_slice(2, 2, &[1.0, 0.5, 0.5, 1.0]);
    assert_eq!(decompose(matrix, 0), Err(NewtonError::CurvatureFailure));
  }
}
