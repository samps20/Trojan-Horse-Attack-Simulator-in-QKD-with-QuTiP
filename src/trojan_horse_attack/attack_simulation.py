import qutip as qt
from scipy.stats import poisson
import numpy as np
import math
import matplotlib.pyplot as plt


def initial_state_random_phase(truncate, intensity):
    """Creates a initial coherent state with randomized phase"""
    mu = intensity  # the intensity of the laser
    dim = truncate + 1
    n = np.arange(0, dim)  # all the Fock states

    probs = poisson.pmf(n, mu)  # returns the probability mass function for
    # mu and each element of n
    prob_list = probs.tolist()

    rho = sum(prob_list[i] * qt.fock_dm(dim, n[i]) for i in range(0, len(prob_list)))
    return (rho, len(n), prob_list)


def channel(dim, rho_n, transmitivity):
    """Calculates the resulting density function after a diagonalized Fock state goes through a channel
    with a given transmitivity"""
    final_state = 0
    for n in range(0, dim):  # first sum

        inner_sum = 0
        for l in range(0, n + 1):  # second sum
            coef = math.comb(n, l) * transmitivity ** (n - l) * (1 - transmitivity) ** l
            state = qt.basis(dim, n - l)
            rho_channel = qt.ket2dm(state)
            total = coef * rho_channel
            inner_sum += total

        total_coef = rho_n[n] * inner_sum
        final_state += total_coef

    return final_state


def fock_probs(rho):
    """For a given mixed state, rho, this function retrieves the probability of each
    pure state happening, i.e. P(n)=<n|rho|n>"""
    probs = np.real(np.diag(rho.full()))  # .full turns rho into a bidimensional array
    probs_pos = np.clip(
        probs, 0.0, None
    )  # ensures that no matter how small prob is never <0
    total = probs_pos.sum()
    """
    Below each probability is again normalized by the total value. Typically, total will not be 1,
    but extremely close to it and so will be the trace of the state. If this is skipped too many
    times, the difference will be important. It is thus better to correct for that small deviation
    """
    return probs_pos / total if total > 0 else probs_pos


def component_in_circuit(state, reflectivity, transmitivity, isreturn):
    """Returns the state that is reflected and the state that is transmitted for each component"""
    state_probs = fock_probs(state)

    if isreturn == True:
        transmitted_state = channel(len(state_probs), state_probs, transmitivity)
        return transmitted_state
    elif isreturn == False:
        reflected_state = channel(len(state_probs), state_probs, reflectivity)
        transmitted_state = channel(len(state_probs), state_probs, transmitivity)
        """
        It returns both states
        """
        return reflected_state, transmitted_state


def return_travel(components, component_number, state, coef):
    """Return the exit state from the apparatus after backwards propagation through
    preceding components, together with the accumulated coefficient for that path.
    To call this function, components is the list of components, component_number
    is the number of the first component it will go through after reflection (i.e. if
    it was reflected on component 3 component_number will be 2),state is the reflected
    state from the reflecting component and coef is the reflectivity of the reflecting component
    """
    idx = component_number - 1
    reflectivity = components[idx][2]
    transmitivity = components[idx][3]

    eco_state = component_in_circuit(state, reflectivity, transmitivity, isreturn=True)
    next_coef = coef * transmitivity

    if component_number == 1:
        return eco_state, next_coef

    return return_travel(components, component_number - 1, eco_state, coef=next_coef)


def circuit(components, initial_state):
    current_state = initial_state
    results = []  # save tuples (exit_state, total_coeff)

    for pos, _dist, refl, trans in components:
        reflected_state, transmitted_state = component_in_circuit(
            current_state, refl, trans, isreturn=False
        )

        if pos == 1:
            exit_state = reflected_state
            total_coeff = refl
        else:
            exit_state, total_coeff = return_travel(
                components, pos - 1, reflected_state, refl
            )

        results.append((exit_state, total_coeff))
        current_state = transmitted_state

    return results


# this function is "not" physically true. In a real world system, we would not know
# the distance between components (at least in the setting studied in this simulation)
# nevertheless, for the sake of proving the simulation, one must "design" the apparatus
# and thus choose certain distances for each of the components.
def calculate_distance(fiber_length, components):
    """
    Calculates the distance travelled by each returned state
    """
    distances = []
    for comp in components:
        distances.append(2 * (fiber_length + comp[1]))
    return distances


def photon_expectation(rho, truncate):
    dim = truncate + 1
    n_op = qt.num(dim)
    return float(qt.expect(n_op, rho))


def execution(
    truncate, intensity, fiber_length, transmitivity_fiber, speed_fiber, components
):
    """
    First step
    Create the initial state
    """
    initial_state, n_photons, prob_state = initial_state_random_phase(
        truncate, intensity
    )

    """
    Second step
    State goes through the optical fiber to the apparatus
    """
    state_after_channel = channel(n_photons, prob_state, transmitivity_fiber)

    """
    Third step
    Simulation of the inner reflections and transmissions inside the apparatus
    """
    results_apparatus = circuit(components, state_after_channel)

    """
    Fourth step
    simulates the return to Eve trough the optical fiber
    """
    final_state = []
    final_coeffs = []
    distances = calculate_distance(fiber_length, components)
    for result in results_apparatus:
        final_state.append(result[0])
        final_coeffs.append(result[1] * transmitivity_fiber**2)
        # multiply two times by the fiber's transmitivity to account for the two travels

    """
    Fifth step
    Analysis of results
    """
    time = np.array(distances) / speed_fiber

    y_vals = np.array(
        [
            photon_expectation(st, truncate) * coeff
            for st, coeff in zip(final_state, final_coeffs)
        ]
    )

    # Choose a positive floor below the smallest echo for log scale
    min_positive = np.min(y_vals[y_vals > 0]) if np.any(y_vals > 0) else 1e-9
    y_floor = 10 ** (np.floor(np.log10(min_positive)) - 1)

    plt.figure(figsize=(8, 4.5))
    plt.yscale("log")
    plt.vlines(time, y_floor, y_vals, linewidth=2, label="Echo amplitude")
    plt.scatter(time, y_vals, zorder=3, label="Reflected echoes")
    plt.axhline(
        y_floor,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"Plot floor ({y_floor:.0e})",
    )

    plt.ylim(bottom=y_floor)
    plt.xlabel("Arrival time (s)")
    plt.ylabel(
        r"Expected photon weight $\langle \hat{n} \rangle \cdot c_{\mathrm{total}}$"
    )
    plt.title("Reflected echo signal vs. arrival time (log scale)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Format: [position, distance inside apparatus (m), reflectivity, transmitivity]
    components_list = [
        [1, 0.8, 0.005, 0.96],
        [2, 1.9, 0.015, 0.92],
        [3, 3.4, 0.030, 0.88],
        [4, 5.1, 0.08, 0.74],
        [5, 7.0, 0.250, 0.70],
    ]

    execution(
        truncate=12,
        intensity=0.1,
        fiber_length=20,
        transmitivity_fiber=0.95,
        speed_fiber=204218000,
        components=components_list,
    )
