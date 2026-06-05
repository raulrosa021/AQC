import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.ndimage import gaussian_filter1d



sx = np.array([[0, 1],
               [1, 0]], dtype=complex)

sz = np.array([[1, 0],
               [0,-1]], dtype=complex)

id2 = np.eye(2, dtype=complex)



def pauli_on_site(pauli, site, N):

    op = None

    for i in range(N):

        local = pauli if i == site else id2

        op = local if op is None else np.kron(op, local)

    return op



def build_H0(N, sx_ops):

    H0 = np.zeros_like(sx_ops[0])

    for op in sx_ops:
        H0 += op

    return H0


def build_H1(N, Jij, sz_ops):

    H1 = np.zeros((2**N, 2**N), dtype=complex)

    for i in range(N):
        for j in range(i+1, N):
            H1 += Jij[i, j] * (sz_ops[i] @ sz_ops[j])

    H1 = H1 / N   
    
    return H1




def entanglement_entropy(psi, N):

    NA = N // 2
    NB = N - NA

    psi_matrix = psi.reshape(2**NA, 2**NB)

    rhoA = psi_matrix @ psi_matrix.conj().T

    vals = np.linalg.eigvalsh(rhoA)

    vals = vals[vals > 1e-12]

    return -np.sum(vals * np.log2(vals))



def lambda_linear(t, T):

    return t / T


def lambda_smooth(t, T):

    s = t / T

    return s**(1/2)
def lambda_quadratic(t, T):

    return (t / T)**2

def evolve_unitary(H0,
                   H1,
                   psi_init,
                   T,
                   protocol,
                   steps=200):

    dt = T / steps

    psi = psi_init.copy()

    times = []

    norms = []

    for k in range(steps):

        t = k * dt



        lam = protocol(t + dt, T)


        H = (1 - lam)*H0 + lam*H1



        vals, vecs = eigh(H)

        U = (
            vecs
            @ np.diag(np.exp(-1j * vals * dt))
            @ vecs.conj().T
        )

        psi = U @ psi

        times.append(t)

        norms.append(np.linalg.norm(psi))

    return psi, np.array(times), np.array(norms)



def success_probability(psi_final, psi_target):

    return np.abs(
        np.vdot(psi_target, psi_final)
    )**2


def compute_gap_and_entropy(H0,
                            H1,
                            N,
                            num_points=200):


    lambdas1 = np.linspace(0, 0.9, 200, endpoint=False)
    lambdas2 = np.linspace(0.9, 1, 200)

    lambdas = np.concatenate([lambdas1, lambdas2])

    gaps = []
    entropies = []

    for lam in lambdas:

        H = (1 - lam)*H0 + lam*H1

        vals, vecs = eigh(H)

        psi0 = vecs[:,0]

        gaps.append(vals[1] - vals[0])

        entropies.append(entanglement_entropy(psi0, N))

    gaps = np.array(gaps)
    entropies = np.array(entropies)

    lambda_crit = lambdas[np.argmin(gaps)]

    return (
        lambdas,
        gaps,
        entropies,
        lambda_crit
    )




if __name__ == "__main__":



    N = 8

    seed = 1

    np.random.seed(seed)

    print("ANÁLISIS PRINCIPAL N = 8")


    Jij = np.random.normal(
        0,
        1,
        size=(N, N)
    )

    Jij = np.triu(Jij,1)
    Jij = Jij + Jij.T




    sx_ops = [
        pauli_on_site(sx, i, N)
        for i in range(N)
    ]

    sz_ops = [
        pauli_on_site(sz, i, N)
        for i in range(N)
    ]



    H0 = build_H0(N, sx_ops)

    H1 = build_H1(N, Jij, sz_ops)



    (
        lambdas,
        gaps,
        entropies,
        lambda_crit
    ) = compute_gap_and_entropy(
        H0,
        H1,
        N
    )

    print("Gap mínimo =", np.min(gaps))

    print("λ crítico =", lambda_crit)



    gaps_smooth = gaps



    plt.figure(figsize=(8,5))

    plt.plot(
        lambdas,
        gaps_smooth,
        linewidth=2
    )

    plt.xlabel("λ")

    plt.ylabel("Gap Δ")

    plt.title("Gap energético (N=8)")

    plt.grid()

    plt.show()



    plt.figure(figsize=(8,5))

    plt.plot(
        lambdas,
        entropies,
        linewidth=2
    )

    plt.xlabel("λ")

    plt.ylabel("Entropía S")

    plt.title("Entrelazamiento (N=8)")

    plt.grid()

    plt.show()



    vals0, vecs0 = eigh(H0)

    psi_init = vecs0[:,0]

    vals1, vecs1 = eigh(H1)

    psi_target = vecs1[:,0]



    T_values = np.linspace(1, 200, 20)

    probs_linear = []

    probs_smooth = []

    probs_quad = []


    for T in T_values:

        

        psi_final, times, norms = evolve_unitary(
            H0,
            H1,
            psi_init,
            T,
            lambda_linear
        )

        probs_linear.append(
            success_probability(
                psi_final,
                psi_target
            )
        )



        psi_final, _, _ = evolve_unitary(
            H0,
            H1,
            psi_init,
            T,
            lambda_smooth
        )

        probs_smooth.append(
            success_probability(
                psi_final,
                psi_target
            )
        )

        psi_final, _, _ = evolve_unitary(
            H0,
            H1,
            psi_init,
            T,
            lambda_quadratic
        )

        probs_quad.append(
            success_probability(
                psi_final,
                psi_target
            )
        )


    plt.figure(figsize=(8,5))

    plt.plot(
        T_values,
        probs_linear,
        marker='o',
        linewidth=2,
        label='Lineal'
    )

    plt.plot(
        T_values,
        probs_smooth,
        marker='s',
        linewidth=2,
        label='Raíz'
    )
    plt.plot(
        T_values,
        probs_quad,
        marker='v',
        linewidth=2,
        label='Cuadratica'
    )

    plt.xlabel("Tiempo total T")

    plt.ylabel("Probabilidad de éxito")

    plt.title("Comparación de protocolos (N=8)")

    plt.legend()

    plt.grid()

    plt.show()



    plt.figure(figsize=(8,5))

    plt.plot(
        times,
        norms,
        linewidth=2
    )

    plt.xlabel("t")

    plt.ylabel("||ψ||")

    plt.title("Conservación de norma")

    plt.grid()

    plt.show()

    

    print("COMPARACIÓN ENTRE N = 2,4,8")

    N_values = [2, 4, 8]

    min_gaps = []

    max_entropies = []

    lambda_critics = []



    fig_gap, ax_gap = plt.subplots(figsize=(8,5))

    fig_entropy, ax_entropy = plt.subplots(figsize=(8,5))

    fig_success, ax_success = plt.subplots(figsize=(8,5))



    for N in N_values:

        print(f"\nAnalizando N = {N}")

        np.random.seed(seed)

        Jij = np.random.normal(
            0,
            1,
            size=(N, N)
        )

        Jij = np.triu(Jij, 1)

        sx_ops = [
            pauli_on_site(sx, i, N)
            for i in range(N)
        ]

        sz_ops = [
            pauli_on_site(sz, i, N)
            for i in range(N)
        ]

        H0 = build_H0(N, sx_ops)

        H1 = build_H1(N, Jij, sz_ops)

        (
            lambdas,
            gaps,
            entropies,
            lambda_crit
        ) = compute_gap_and_entropy(
            H0,
            H1,
            N
        )

        gaps_smooth = gaussian_filter1d(
            gaps,
            sigma=2
        )

        min_gaps.append(np.min(gaps))

        max_entropies.append(np.max(entropies))

        lambda_critics.append(lambda_crit)



        ax_gap.plot(
            lambdas,
            gaps_smooth,
            linewidth=2,
            label=f"N={N}"
        )

    

        ax_entropy.plot(
            lambdas,
            entropies,
            linewidth=2,
            label=f"N={N}"
        )



        vals0, vecs0 = eigh(H0)

        psi_init = vecs0[:,0]

        vals1, vecs1 = eigh(H1)

        psi_target = vecs1[:,0]

        probs_linear = []

        probs_smooth = []

        probs_quad = []


        for T in T_values:

            psi_final, _, _ = evolve_unitary(
                H0,
                H1,
                psi_init,
                T,
                lambda_linear,
                steps=120
            )

            probs_linear.append(
                success_probability(
                    psi_final,
                    psi_target
                )
            )

            psi_final, _, _ = evolve_unitary(
                H0,
                H1,
                psi_init,
                T,
                lambda_smooth,
                steps=120
            )

            probs_smooth.append(
                success_probability(
                    psi_final,
                    psi_target
                )
            )
            psi_final, _, _ = evolve_unitary(
                H0,
                H1,
                psi_init,
                T,
                lambda_quadratic,
                steps=120
            )

            probs_quad.append(
                success_probability(
                    psi_final,
                    psi_target
                )
            )



        ax_success.plot(
            T_values,
            probs_linear,
            marker='o',
            linestyle='--',
            linewidth=2,
            label=f"Lineal N={N}"
        )

        ax_success.plot(
            T_values,
            probs_smooth,
            marker='s',
            linewidth=2,
            label=f"Raíz N={N}"
        )
        ax_success.plot(
            T_values,
            probs_quad,
            marker='v',
            linewidth=2,
            label=f"Cuadr. N={N}"
        )


    ax_gap.set_xlabel("λ")

    ax_gap.set_ylabel("Gap Δ")

    ax_gap.set_title("Gap energético para distintos N")

    ax_gap.legend()

    ax_gap.grid()

    ax_entropy.set_xlabel("λ")

    ax_entropy.set_ylabel("Entropía S")

    ax_entropy.set_title("Entrelazamiento para distintos N")

    ax_entropy.legend()

    ax_entropy.grid()

    ax_success.set_xlabel("Tiempo total T")

    ax_success.set_ylabel("Probabilidad de éxito")

    ax_success.set_title(
        "Comparación de protocolos para distintos N"
    )

    ax_success.legend()

    ax_success.grid()

    plt.show()


    plt.figure(figsize=(8,5))

    plt.plot(
        N_values,
        min_gaps,
        marker='o',
        linewidth=2
    )

    plt.xlabel("N")

    plt.ylabel("Gap mínimo")

    plt.title("Escalado del gap mínimo")

    plt.grid()

    plt.show()


    print("RESUMEN GLOBAL")

    for i, N in enumerate(N_values):

        print(
            f"N={N}: "
            f"gap mínimo={min_gaps[i]:.6e}, "
            f"λ crítico={lambda_critics[i]:.4f}, "
            f"S_max={max_entropies[i]:.4f}"
        )



N = 8

num_realizations = 20

all_gaps = []

all_entropies = []

for seed in range(num_realizations):

    np.random.seed(seed)

    Jij = np.random.normal(
        0,
        1,
        size=(N, N)
    )

    Jij = np.triu(Jij, 1)

    sx_ops = [
        pauli_on_site(sx, i, N)
        for i in range(N)
    ]

    sz_ops = [
        pauli_on_site(sz, i, N)
        for i in range(N)
    ]

    H0 = build_H0(N, sx_ops)

    H1 = build_H1(N, Jij, sz_ops)

    lambdas, gaps, entropies, _ = compute_gap_and_entropy(
        H0,
        H1,
        N
    )

    all_gaps.append(gaps)

    all_entropies.append(entropies)



all_gaps = np.array(all_gaps)

mean_gaps = np.mean(all_gaps, axis=0)

std_gaps = np.std(all_gaps, axis=0)



plt.figure(figsize=(8,5))

plt.plot(
    lambdas,
    mean_gaps,
    linewidth=2,
    label="Gap medio"
)

plt.fill_between(
    lambdas,
    mean_gaps - std_gaps,
    mean_gaps + std_gaps,
    alpha=0.3
)

plt.xlabel("λ")

plt.ylabel("Gap Δ")

plt.title(
    "Gap promedio sobre realizaciones aleatorias"
)

plt.grid()

plt.legend()

plt.show()


all_entropies = np.array(all_entropies)

mean_ent = np.mean(all_entropies, axis=0)

std_ent = np.std(all_entropies, axis=0)



plt.figure(figsize=(8,5))

plt.plot(
    lambdas,
    mean_ent,
    linewidth=2,
    label="Entropía media"
)

plt.fill_between(
    lambdas,
    mean_ent - std_ent,
    mean_ent + std_ent,
    alpha=0.3
)

plt.xlabel("λ")

plt.ylabel("Entropía S")

plt.title(
    "Entropía promedio sobre realizaciones aleatorias"
)

plt.grid()

plt.legend()

plt.show()
