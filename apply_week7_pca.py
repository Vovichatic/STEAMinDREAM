from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
PREFIX = "Неделя 7_НС_Нейтроны"
INPUT = ROOT / "data/coursework" / f"{PREFIX}_Данные.csv"
OUTPUT = ROOT / "solutions/pca"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Rows are observations and columns are signal samples.  The explicit
    # transpose matches C = cov(X^T) from the seminar material.
    x = np.loadtxt(INPUT, delimiter=",", dtype=np.float64)
    x_t = x.T
    c = np.cov(x_t)

    # eigh is appropriate because a covariance matrix is symmetric.
    eigenvalues, eigenvectors = np.linalg.eigh(c)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    total_variance = eigenvalues.sum()
    explained_variance_ratio = eigenvalues / total_variance
    cumulative_explained_variance = np.cumsum(explained_variance_ratio)

    np.savetxt(
        OUTPUT / f"{PREFIX}_C.csv",
        c,
        delimiter=",",
        fmt="%.17g",
    )
    np.savetxt(
        OUTPUT / f"{PREFIX}_Собственные_значения.csv",
        np.column_stack(
            (
                np.arange(1, eigenvalues.size + 1),
                eigenvalues,
                explained_variance_ratio,
                cumulative_explained_variance,
            )
        ),
        delimiter=",",
        header="component,eigenvalue,explained_variance_ratio,cumulative_explained_variance_ratio",
        comments="",
        fmt=["%d", "%.17g", "%.17g", "%.17g"],
    )
    np.savetxt(
        OUTPUT / f"{PREFIX}_Собственные_векторы.csv",
        eigenvectors,
        delimiter=",",
        fmt="%.17g",
    )

    # As in the seminar notebook: show the explained variance and the
    # observations projected onto the first two principal components.
    component_numbers = np.arange(1, eigenvalues.size + 1)
    x_centered = x - x.mean(axis=0)
    scores = x_centered @ eigenvectors[:, :3]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    axes[0].bar(
        component_numbers,
        explained_variance_ratio,
        alpha=0.7,
        label="Отдельная компонента",
    )
    axes[0].plot(
        component_numbers,
        cumulative_explained_variance,
        "o-",
        color="red",
        markersize=3,
        label="Накопленная",
    )
    axes[0].set_xlabel("Номер главной компоненты")
    axes[0].set_ylabel("Доля объяснённой дисперсии")
    axes[0].set_title("Дисперсия по первым 50 компонентам")
    axes[0].set_xlim(0, 51)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(scores[:, 0], scores[:, 1], s=10, alpha=0.7)
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].set_title("Проекция сигналов на первые две главные компоненты")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUTPUT / f"{PREFIX}_PCA_графики.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(eigenvectors[:, 0], label="PC1")
    ax.plot(eigenvectors[:, 1], label="PC2")
    ax.set_xlabel("Номер отсчёта в сигнале")
    ax.set_ylabel("Коэффициент собственного вектора")
    ax.set_title("Первые два собственных вектора ковариационной матрицы")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{PREFIX}_PCA_собственные_векторы.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    points = ax.scatter(
        scores[:, 0],
        scores[:, 1],
        scores[:, 2],
        c=scores[:, 0],
        cmap="viridis",
        s=10,
        alpha=0.75,
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("3D-проекция сигналов на первые три главные компоненты")
    fig.colorbar(points, ax=ax, label="Значение PC1", shrink=0.7)
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{PREFIX}_PCA_3D_проекция.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"X shape: {x.shape}")
    print(f"X^T shape: {x_t.shape}")
    print(f"C shape: {c.shape}")
    print(f"Largest eigenvalue: {eigenvalues[0]:.17g}")
    print(f"Largest explained variance ratio: {explained_variance_ratio[0]:.17g}")
    print(f"Sum of eigenvalues: {total_variance:.17g}")


if __name__ == "__main__":
    main()
