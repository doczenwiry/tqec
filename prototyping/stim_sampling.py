import matplotlib.pyplot as plt
import numpy
import stim
from matplotlib.ticker import FuncFormatter


def _pauli_observables_as_mpp(circuit: stim.Circuit) -> stim.Circuit:
    converted = stim.Circuit()
    for instruction in circuit.flattened():
        assert isinstance(instruction, stim.CircuitInstruction)
        targets = instruction.targets_copy()
        if instruction.name == "OBSERVABLE_INCLUDE" and any(
            t.is_x_target or t.is_y_target or t.is_z_target for t in targets
        ):
            product = []
            for i, t in enumerate(targets):
                if i > 0:
                    product.append(stim.target_combiner())
                product.append(t)
            converted.append("MPP", product)
            converted.append(
                "OBSERVABLE_INCLUDE", [stim.target_rec(-1)], instruction.gate_args_copy()
            )
        else:
            converted.append(instruction)
    return converted


# Thanks, Claude.AI (December 2026)
def sample_observable(
    scenario: str,
    circuit: stim.Circuit,
    title: str = "Sampling results",
    label: str = "Scenario",
    labels: list[str] | None = None,
    shots=1e6,
    figsize: tuple[float, float] = (11, 5),
    fontsize: int = 12,
    seed: int = 42,
):
    """Perform sampling of the observables in the circuit for plotting distribution."""
    converted = _pauli_observables_as_mpp(circuit.without_noise())
    measurements = converted.compile_sampler(seed=seed).sample(shots=int(shots))
    _, observables = converted.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=measurements, separate_observables=True
    )

    ones = numpy.count_nonzero(observables, axis=0)
    zeros = int(shots) - ones
    n_obs = observables.shape[1]

    x = numpy.arange(n_obs)
    width = 0.45
    fig, ax = plt.subplots(figsize=figsize)
    bars0 = ax.bar(x - width / 2, zeros, width, label="0", color="indianred")
    bars1 = ax.bar(x + width / 2, ones, width, label="1", color="seagreen")
    for bars in (bars0, bars1):
        ax.bar_label(
            bars,
            labels=[f"{100.0 * b.get_height() / shots:.2f}%" for b in bars],
            fontsize=fontsize,
        )

    xticks = [labels[i] if labels is not None else f"O{i}" for i in x]
    ax.set_xticks(x, xticks, fontsize=fontsize)
    ax.set_xlabel(label)
    ax.set_ylabel("Fraction")
    ax.legend(title="Measured", loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_ylim(0, 1.075 * shots)

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / shots:.1f}"))
    ax.text(
        0.0,
        1.01,
        f"{shots:.0e} shots".replace("e+0", "e").replace("e+", "e"),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=fontsize,
    )

    fig.suptitle(title)
    plt.show()
