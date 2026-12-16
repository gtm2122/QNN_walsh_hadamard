"""Three-qubit Walsh-compressed Pauli feature maps + variational classifier.

Install: pip install 'qiskit>=1.2' numpy scipy matplotlib
Run:     python qnn_walsh_pfm_experiment.py --maxiter 90 --restarts 1

No Aer, qiskit-machine-learning, or backend credentials are required.

FEATURE FAMILIES (qubits numbered q0,q1,q2):
  mixed:    X0 + Z0Z1 + Z2
  diagonal: Z0Z1Z2 + Z0Z1 + Z2 + Z1Z2
  z_only:   Z0 + Z1 + Z2

The mixed family has commuting block {X0,Z2}, diagonalized by H(q0),
and diagonal block {Z0Z1}. Their product is a first-order Trotter
approximation of exp(i*(a X0 + b Z0Z1 + c Z2)).

Unlike a general Clifford diagonalization algorithm, this demonstration uses
commuting blocks admitting *local Hadamard* basis changes. Walsh transforms
act only on the diagonal Hermitian generators of those blocks.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Pauli, Statevector

NQ = 3
N = 1 << NQ
SEED = 2026


# ================================================================
# 1. Walsh-Hadamard transform: coefficient j of eigenphase f(z)
#    a_j = 2^{-n} sum_z f(z) (-1)^{popcount(j & z)}.
#    Qubit q corresponds to bit q in the state-vector index z.
# ================================================================
def fast_walsh_hadamard(values: np.ndarray) -> np.ndarray:
    """Unnormalized FWHT; applying it twice returns N * original."""
    out = np.asarray(values, dtype=float).copy().reshape(-1)
    n = len(out)
    if n < 1 or n & (n - 1):
        raise ValueError('Input length must be a power of two.')
    step = 1
    while step < n:
        for start in range(0, n, 2 * step):
            left = out[start:start + step].copy()
            right = out[start + step:start + 2 * step].copy()
            out[start:start + step] = left + right
            out[start + step:start + 2 * step] = left - right
        step *= 2
    return out


def walsh_coefficients(eigenphases: np.ndarray) -> np.ndarray:
    """Return all normalized Walsh coefficients of a REAL diagonal generator.

    Do not pass unit-modulus e^{i f(z)} entries! The transform acts on the
    eigenphase generator f(z), not directly on diagonal entries of exp(i F).
    """
    return fast_walsh_hadamard(eigenphases) / len(eigenphases)


def walsh_reconstruct(coefficients: np.ndarray) -> np.ndarray:
    """Reconstruct f(z) = sum_j a_j (-1)^{popcount(j & z)}."""
    return fast_walsh_hadamard(coefficients)


def walsh_mask_label(mask: int) -> str:
    """Qiskit Pauli string: rightmost character acts on qubit 0."""
    return ''.join('Z' if (mask >> q) & 1 else 'I'
                   for q in reversed(range(NQ)))


def z_eigenvalue(mask: int, basis_integer: int) -> int:
    return -1 if (mask & basis_integer).bit_count() & 1 else 1


# ================================================================
# 2. Three feature-map families
# ================================================================
@dataclass(frozen=True)
class Term:
    mask: int           # Z-string after common Clifford basis change
    amplitude: float    # fixed phase amplitude; not a learned parameter
    x_bits: tuple[int, ...]  # x dependency: product of (2*x_q - 1)
    physical_label: str

    def angle(self, x: np.ndarray) -> float:
        result = self.amplitude
        for q in self.x_bits:
            result *= 2.0 * float(x[q]) - 1.0
        return result


@dataclass(frozen=True)
class Block:
    hadamards: tuple[int, ...]
    terms: tuple[Term, ...]


FAMILIES: dict[str, tuple[Block, ...]] = {
    'mixed': (
        Block((0,), (  # H0 X0 H0 = Z0, while Z2 remains Z2
            Term(0b001, 0.95, (0,), 'X0'),
            Term(0b100, 0.36, (2,), 'Z2'),
        )),
        Block((), (
            Term(0b011, 0.78, (0, 1), 'Z0Z1'),
        )),
    ),
    'diagonal': (
        Block((), (
            Term(0b111, 0.93, (0, 1, 2), 'Z0Z1Z2'),
            Term(0b011, 0.76, (0, 1), 'Z0Z1'),
            Term(0b100, 0.34, (2,), 'Z2'),
            Term(0b110, 0.53, (1, 2), 'Z1Z2'),
        )),
    ),
    'z_only': (
        Block((), (
            Term(0b001, 0.93, (0,), 'Z0'),
            Term(0b010, 0.67, (1,), 'Z1'),
            Term(0b100, 0.39, (2,), 'Z2'),
        )),
    ),
}


def phase_vector(block: Block, x: np.ndarray, angle_scale: float) -> np.ndarray:
    """Diagonal entries f(z) of the conjugated Hermitian generator."""
    return np.array([
        sum(angle_scale * term.angle(x) * z_eigenvalue(term.mask, z)
            for term in block.terms)
        for z in range(N)
    ], dtype=float)


def selected_masks(family: str, keep_total: Optional[int]) -> dict[int, set[int]]:
    """Select a FIXED global set across all commuting blocks.

    Ranking by |a_j| at x=000 is equivalent to ranking by mean |a_j|
    over the 8 inputs for the +/-1 feature functions used here.
    """
    x_ref = np.zeros(NQ, dtype=int)
    ranked = []
    for block_no, block in enumerate(FAMILIES[family]):
        coeffs = walsh_coefficients(phase_vector(block, x_ref, 1.0))
        for mask, c in enumerate(coeffs):
            if abs(c) > 1e-10 and mask != 0:
                ranked.append((abs(c), block_no, mask))
    ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
    if keep_total is None:
        keep_total = len(ranked)
    if not 1 <= keep_total <= len(ranked):
        raise ValueError(f'{family}: keep_total must be in 1..{len(ranked)}')
    selected: dict[int, set[int]] = {i: set() for i in range(len(FAMILIES[family]))}
    for _, block_no, mask in ranked[:keep_total]:
        selected[block_no].add(mask)
    return selected


def append_exp_i_z_string(qc: QuantumCircuit, mask: int, coefficient: float) -> None:
    """Implement exp(+i coefficient * product_{q in mask} Z_q).

    RZ(theta) = exp(-i theta Z/2), hence theta = -2*coefficient.
    """
    if abs(coefficient) < 1e-12 or mask == 0:
        return  # mask=0 is a global phase; all our examples have a_0=0
    qubits = [q for q in range(NQ) if (mask >> q) & 1]
    target = qubits[-1]
    for control in qubits[:-1]:
        qc.cx(control, target)
    qc.rz(-2.0 * coefficient, target)
    for control in reversed(qubits[:-1]):
        qc.cx(control, target)


def append_block(qc: QuantumCircuit, block: Block, x: np.ndarray,
                 angle_scale: float, keep: Optional[set[int]]) -> float:
    """Append C exp(i F_truncated) C^dagger in chronological gate order.

    If keep is None: direct exact Pauli-string rotations (original baseline).
    Otherwise: compute ALL Walsh coefficients of the diagonal generator,
    then implement only those in keep. Returns sum of omitted |coefficients|.
    """
    # Here C = tensor(H on specified qubits), so C^dagger = C.
    for q in block.hadamards:
        qc.h(q)

    if keep is None:
        for term in block.terms:
            append_exp_i_z_string(qc, term.mask, angle_scale * term.angle(x))
        omitted = 0.0
    else:
        coeffs = walsh_coefficients(phase_vector(block, x, angle_scale))
        omitted = 0.0
        for mask, c in enumerate(coeffs):
            if abs(c) < 1e-12:
                continue
            if mask in keep:
                append_exp_i_z_string(qc, mask, float(c))
            elif mask != 0:
                omitted += abs(float(c))
            # constant (identity) Walsh component: global phase, omitted safely

    for q in block.hadamards:
        qc.h(q)
    return omitted


def feature_map(x: np.ndarray, family: str, *, feature_reps: int = 2,
                trotter_steps: int = 2, keep_total: Optional[int] = None,
                include_h: bool = True) -> tuple[QuantumCircuit, float]:
    """Return encoder and rigorous operator-norm truncation-error bound.

    Each feature repetition includes H^tensor n, followed by an ordered product
    of commuting blocks (with r Trotter steps for the mixed family).
    """
    qc = QuantumCircuit(NQ)
    keep_by_block = selected_masks(family, keep_total) if keep_total is not None else None
    omitted_bound = 0.0
    r = trotter_steps if family == 'mixed' else 1
    for _ in range(feature_reps):
        if include_h:
            for q in range(NQ):
                qc.h(q)
        for _ in range(r):
            for index, block in enumerate(FAMILIES[family]):
                subset = None if keep_by_block is None else keep_by_block[index]
                omitted_bound += append_block(qc, block, x, 1.0 / r, subset)
    return qc, omitted_bound


# ================================================================
# 3. Shared trainable QNN: Ry-Rz rotations + CNOT entanglement
# ================================================================
def parameter_count(variational_layers: int) -> int:
    return NQ * (2 * variational_layers + 1)


def ansatz(theta: np.ndarray, variational_layers: int) -> QuantumCircuit:
    qc = QuantumCircuit(NQ)
    i = 0
    for _ in range(variational_layers):
        for q in range(NQ):
            qc.ry(float(theta[i]), q)
            qc.rz(float(theta[i + 1]), q)
            i += 2
        qc.cx(0, 1)
        qc.cx(1, 2)
    for q in range(NQ):
        qc.ry(float(theta[i]), q)
        i += 1
    assert i == len(theta)
    return qc


def feature_states(X: np.ndarray, family: str, keep_total: Optional[int],
                   feature_reps: int, trotter_steps: int) -> np.ndarray:
    return np.array([
        Statevector.from_instruction(feature_map(x, family,
            feature_reps=feature_reps, trotter_steps=trotter_steps,
            keep_total=keep_total)[0]).data
        for x in X
    ])


def probability_one(states: np.ndarray, theta: np.ndarray,
                    variational_layers: int) -> np.ndarray:
    """Born probability of observing qubit q0=1 (statevector simulation)."""
    U = Operator(ansatz(theta, variational_layers)).data
    evolved = states @ U.T  # one row = a column statevector transposed
    return (np.abs(evolved[:, [j for j in range(N) if j & 1]]) ** 2).sum(axis=1)


def train_classifier(states_train: np.ndarray, y_train: np.ndarray,
                     states_test: np.ndarray, y_test: np.ndarray,
                     theta_initial: np.ndarray, variational_layers: int,
                     maxiter: int):
    """Optimize cross entropy with exact parameter-shift gradients."""
    last = {'theta': None, 'loss': None, 'grad': None}

    def loss_gradient(theta: np.ndarray):
        if last['theta'] is not None and np.array_equal(theta, last['theta']):
            return last['loss'], last['grad']
        prob = probability_one(states_train, theta, variational_layers)
        clipped = np.clip(prob, 1e-7, 1.0 - 1e-7)
        loss = -np.mean(y_train * np.log(clipped) + (1-y_train)*np.log(1-clipped))
        dloss_dp = (clipped - y_train) / (clipped * (1.0-clipped) * len(y_train))
        grad = np.empty(len(theta), dtype=float)
        for k in range(len(theta)):
            plus = theta.copy(); plus[k] += np.pi/2
            minus = theta.copy(); minus[k] -= np.pi/2
            dp = 0.5 * (probability_one(states_train, plus, variational_layers)
                        - probability_one(states_train, minus, variational_layers))
            grad[k] = np.dot(dloss_dp, dp)
        last.update(theta=theta.copy(), loss=loss, grad=grad)
        return loss, grad

    result = minimize(loss_gradient, theta_initial, method='L-BFGS-B', jac=True,
                      options={'maxiter': maxiter, 'ftol': 1e-11})
    p_train = probability_one(states_train, result.x, variational_layers)
    p_test = probability_one(states_test, result.x, variational_layers)
    metrics = {
        'train_loss': float(loss_gradient(result.x)[0]),
        'train_accuracy': float(np.mean((p_train >= 0.5) == y_train)),
        'test_accuracy': float(np.mean((p_test >= 0.5) == y_test)),
        'iterations': int(result.nit),
        'optimizer_success': bool(result.success),
    }
    return result.x, metrics, p_train, p_test


def compiled_resource_counts(qc: QuantumCircuit) -> dict[str, int]:
    # A common native gate basis; these are *logical* basis-gate costs,
    # not actual backend-routed costs or hardware runtime measurements.
    compiled = transpile(qc, basis_gates=['rz','sx','x','cx'],
                         optimization_level=2, seed_transpiler=SEED)
    ops = compiled.count_ops()
    return {
        'depth': compiled.depth(),
        'gate_count': compiled.size(),
        'cx': int(ops.get('cx', 0)),
        'rz': int(ops.get('rz', 0)),
        'qubits': compiled.num_qubits,
    }


def verify_walsh_and_circuits() -> None:
    rng = np.random.default_rng(98)
    f = rng.normal(size=N)
    assert np.allclose(walsh_reconstruct(walsh_coefficients(f)), f)
    for family in FAMILIES:
        x = np.array([1,0,1])
        full_count = sum(len(b.terms) for b in FAMILIES[family])
        orig, _ = feature_map(x, family, keep_total=None)
        full_walsh, _ = feature_map(x, family, keep_total=full_count)
        err = np.linalg.norm(Operator(orig).data - Operator(full_walsh).data, ord=2)
        if err > 1e-10:
            raise AssertionError(f'{family} full Walsh reconstruction error: {err}')
        approx, bound = feature_map(x, family, keep_total=min(2, full_count))
        err = np.linalg.norm(Operator(orig).data - Operator(approx).data, ord=2)
        if err > bound + 1e-9:
            raise AssertionError(f'{family} truncation error {err} > bound {bound}')
        print(f'  {family:9s}: full reconstruction verified; '
              f'truncation error {err:.5f} <= bound {bound:.5f}')


def trotter_diagnostic(x: np.ndarray) -> None:
    # No pre-encoding H gates. These block rotations approximate exp(i H).
    a, c, b = [term.angle(x) for block in FAMILIES['mixed'] for term in block.terms]
    H_matrix = (a * Pauli('IIX').to_matrix()
                + b * Pauli('IZZ').to_matrix()
                + c * Pauli('ZII').to_matrix())
    desired = expm(1j * H_matrix)
    print('\nMixed-family Trotter diagnostic, one encoding repetition, no H layer:')
    for r in (1, 2, 4, 8):
        qc = QuantumCircuit(NQ)
        for _ in range(r):
            for block in FAMILIES['mixed']:
                append_block(qc, block, x, 1.0/r, keep=None)
        error = np.linalg.norm(desired - Operator(qc).data, ord=2)
        print(f'  Trotter steps={r:<2d}: ||exp(iH)-U_r||_2 = {error:.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maxiter', type=int, default=90)
    parser.add_argument('--restarts', type=int, default=1)
    parser.add_argument('--feature-reps', type=int, default=2)
    parser.add_argument('--trotter-steps', type=int, default=2)
    parser.add_argument('--variational-layers', type=int, default=2)
    parser.add_argument('--keep', type=int, default=2,
                        help='Nonzero Walsh coefficients retained in compressed model')
    parser.add_argument('--out', type=Path, default=Path('qnn_walsh_results'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # All eight UNIQUE 3-bit strings, shuffled; independent Bernoulli labels.
    X = np.array([[int((i >> q) & 1) for q in range(NQ)]
                  for i in range(N)], dtype=int)
    rng.shuffle(X)
    # Balanced random labels: exactly 3 of each label in train,
    # and one of each in test (still random labels, not a learnable rule).
    for _ in range(1000):
        y = rng.integers(0, 2, size=N)
        if y[:6].sum() == 3 and y[6:].sum() == 1:
            break
    else:
        raise RuntimeError('Could not sample balanced random labels')
    Xtr, Xte, ytr, yte = X[:6], X[6:], y[:6], y[6:]
    print('Training data (unique 3-bit strings):')
    for x, label in zip(Xtr, ytr):
        print(f'  train x={x.tolist()}  y={label}')
    for x, label in zip(Xte, yte):
        print(f'  TEST  x={x.tolist()}  y={label}')

    print('\nWalsh coefficient demonstration for x=[1,0,1]:')
    example = np.array([1,0,1])
    for family, blocks in FAMILIES.items():
        print(f'  {family}:')
        for ib, block in enumerate(blocks):
            coefficients = walsh_coefficients(phase_vector(block, example, 1.0))
            print('    block', ib, 'common Hadamards', block.hadamards,
                  ':', {walsh_mask_label(j):round(float(c), 4)
                       for j,c in enumerate(coefficients) if abs(c)>1e-10})
    print('\nUnit tests:')
    verify_walsh_and_circuits()
    trotter_diagnostic(example)

    npars = parameter_count(args.variational_layers)
    starts = [rng.uniform(-np.pi, np.pi, size=npars)
              for _ in range(args.restarts)]
    results = []
    predictions = []
    trained_theta: dict[str, np.ndarray] = {}

    print('\nTRAINING (same split, variational layers, and starting points):')
    for family in FAMILIES:
        original_count = sum(len(b.terms) for b in FAMILIES[family])
        if args.keep >= original_count or args.keep < 1:
            raise ValueError(f'--keep must be between 1 and {original_count-1} '
                             f'for family {family}')
        print(f'\n{family}: {original_count} exact terms versus {args.keep} kept')
        kept = selected_masks(family, args.keep)
        print('  Retained masks by block:',
              {i:[walsh_mask_label(m) for m in sorted(ms)] for i,ms in kept.items()})
        for variant, keep_total in [('original', None), ('compressed', args.keep)]:
            states_tr = feature_states(Xtr, family, keep_total,
                                       args.feature_reps, args.trotter_steps)
            states_te = feature_states(Xte, family, keep_total,
                                       args.feature_reps, args.trotter_steps)
            best = None
            for initial in starts:
                outcome = train_classifier(states_tr, ytr, states_te, yte,
                                           initial, args.variational_layers,
                                           args.maxiter)
                if best is None or outcome[1]['train_loss'] < best[1]['train_loss']:
                    best = outcome
            theta, metrics, p_train, p_test = best
            name = f'{family}_{variant}'
            trained_theta[name] = theta
            xc = Xtr[0]
            feat, omitted_bound = feature_map(xc, family,
                feature_reps=args.feature_reps, trotter_steps=args.trotter_steps,
                keep_total=keep_total)
            full = feat.compose(ansatz(theta, args.variational_layers))
            feat_counts = compiled_resource_counts(feat)
            full_counts = compiled_resource_counts(full)
            original_feature = feature_map(xc, family,
                feature_reps=args.feature_reps, trotter_steps=args.trotter_steps,
                keep_total=None)[0]
            op_error = float(np.linalg.norm(Operator(original_feature).data
                             - Operator(feat).data, ord=2))
            row = {
                'name': name, 'family':family, 'variant':variant,
                'original_terms':original_count,
                'kept_terms': original_count if keep_total is None else keep_total,
                'n_trainable_parameters': npars,
                **metrics,
                'feature_depth':feat_counts['depth'],
                'feature_gates':feat_counts['gate_count'],
                'feature_cx':feat_counts['cx'],
                'full_depth':full_counts['depth'],
                'full_gates':full_counts['gate_count'],
                'full_cx':full_counts['cx'],
                'encoder_error_2norm':op_error,
                'encoder_error_bound':omitted_bound,
            }
            results.append(row)
            for subset, xx, yy, probs in [('train', Xtr, ytr, p_train),
                                           ('test', Xte, yte, p_test)]:
                for x, label, p in zip(xx, yy, probs):
                    predictions.append({
                        'name':name, 'subset':subset,
                        'x0':int(x[0]), 'x1':int(x[1]), 'x2':int(x[2]),
                        'label':int(label), 'prob_y1':float(p),
                        'predicted_label':int(p>=0.5)})
            print(f'  {variant:10s} train={metrics["train_accuracy"]:.3f} '
                  f'test={metrics["test_accuracy"]:.3f} '
                  f'loss={metrics["train_loss"]:.4f} '
                  f'features: CX={feat_counts["cx"]}, depth={feat_counts["depth"]} '
                  f'whole: CX={full_counts["cx"]}, depth={full_counts["depth"]} '
                  f'||dU||={op_error:.4f}')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for filename, rows in [('summary.csv', results), ('predictions.csv', predictions)]:
        with (args.out / filename).open('w', newline='') as output:
            w = csv.DictWriter(output, fieldnames=rows[0].keys())
            w.writeheader(); w.writerows(rows)
    np.savez(args.out / 'optimized_parameters.npz', **trained_theta)

    positions = np.arange(len(results))
    names = [r['name'].replace('_original','\noriginal').replace('_compressed','\ncompressed')
             for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(positions, [r['train_accuracy'] for r in results],
                label='Train', alpha=0.8)
    axes[0].scatter(positions, [r['test_accuracy'] for r in results],
                    marker='x', s=80, c='black', label='Test')
    axes[0].set_ylabel('Classification accuracy')
    axes[0].set_ylim(0, 1.1)
    axes[0].legend()
    axes[1].bar(positions, [r['feature_cx'] for r in results], label='Feature CNOTs')
    axes[1].set_ylabel('Compiled encoder CNOT count')
    for ax in axes:
        ax.set_xticks(positions, names, rotation=20, ha='right')
        ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.out / 'comparison.png', dpi=170)
    plt.close(fig)
    print(f'\nSaved results: {args.out.resolve()}')
    print('  summary.csv, predictions.csv, optimized_parameters.npz, comparison.png')
    print('\nCaution: 2 randomly labeled test examples cannot establish generalization.')
    print('The code measures NOISE-FREE statevector accuracy, not device performance.')


if __name__ == '__main__':
    main()
