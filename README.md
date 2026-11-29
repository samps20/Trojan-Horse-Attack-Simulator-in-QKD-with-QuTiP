# Trojan Horse Attack (THA) Simulator in QKD with QuTiP
[![CI](https://github.com/samps20/Trojan-Horse-Attack-Simulator-in-QKD-with-QuTiP/actions/workflows/tests.yml/badge.svg)](https://github.com/samps20/Trojan-Horse-Attack-Simulator-in-QKD-with-QuTiP/actions/workflows/tests.yml)

## Abstract

This module presents a **QuTiP** simulation of a **Trojan Horse Attack** against a Quantum Key Distribution (QKD) system. The probe pulse sent by the eavesdropper (Eve) is modelled as a weak coherent state with random phase, i.e. a diagonal density matrix over the Fock basis following a truncated Poisson distribution. This state travels through the optical fiber, is partially reflected and transmitted by each internal component of the apparatus, and returns to Eve through the preceding components and the fiber. Photon loss in every step is described by a binomial loss channel acting on the bosonic mode. Finally, the program computes the round-trip arrival time of each echo and plots its expected photon weight on a logarithmic scale, in the style of an Optical Time-Domain Reflectometer (OTDR).

---

## Table of Contents

1. [Repository Structure](#1-repository-structure)
2. [Requirements](#2-requirements)
3. [Problem Formulation and Algorithm Derivation](#3-problem-formulation-and-algorithm-derivation)
   - [3.1 What is a Trojan Horse Attack](#31-what-is-a-trojan-horse-attack)
   - [3.2 Noise Modelling in the Bosonic Channel](#32-noise-modelling-in-the-bosonic-channel)
   - [3.3 Conclusion](#33-conclusion)
4. [Implementation and Execution](#4-implementation-and-execution)
5. [Testing](#5-testing)
6. [References](#6-references)
7. [License](#license)

---

## 1. Repository Structure

```
.
├── .github/
│   └── workflows/
│       └── tests.yml              # CI: runs the test suite on every push and pull request
├── src/
│   └── trojan_horse_attack/
│       ├── __init__.py
│       └── attack_simulation.py   # Initial state, loss channel, apparatus circuit, return path and OTDR-style plot
├── tests/
│   └── test_simulation.py
├── .gitignore
├── Figure_1_comp4_refl0.008.png   # Example output (default components)
├── Figure_2_comp4_refl0.08.png    # Example output (component 4 modified)
├── LICENSE                        # MIT License (code)
├── LICENSE-DOC                    # CC BY 4.0 (written content and derivations)
├── pyproject.toml
└── README.md
```

---

## 2. Requirements

* Python 3.10+
* [QuTiP](https://qutip.org/) — used for the Fock-space operators and density matrices (`basis`, `fock_dm`, `ket2dm`, `num`, `expect`).
* [SciPy](https://scipy.org/) — Poisson distribution (`scipy.stats.poisson`).
* [NumPy](https://numpy.org/) and [Matplotlib](https://matplotlib.org/) — array handling and plotting.

Install the package (this also installs the dependencies):

```bash
pip install -e .
```

To also install the development dependencies needed to run the tests (see [Testing](#5-testing)):

```bash
pip install -e ".[dev]"
```

Run with:

```bash
python src/trojan_horse_attack/attack_simulation.py
```

---

## 3. Problem Formulation and Algorithm Derivation

### 3.1 What is a Trojan Horse Attack
In the context of Quantum Cryptography and Quantum Key Distribution (hereafter QKD), the concept of "Trojan Horse Attack" describes a specific technique used to obtain information from a Quantum Key Distribution apparatus without being noticed. To do so, this technique uses the concept of Reflectometry (analysing the light that is backscattered from optical elements) in order to gain insight into each of the components that make up said device.

The idea is simple: the eavesdropper, Eve, has no technical or technological limits, and thus can send beams of light directly into the opening of the QKD device. These beams of light undergo scattering (reflection, transmission) inside the apparatus and come out of it with different intensities and at different moments (depending on the distance the beam travelled before being reflected). Those reflections are then received by Eve and analysed, allowing her to understand the inner components of the QKD device and even gain information about their state (as will be explained later, one could find changes in the reflection depending on the configuration of the phase modulator, for instance).

This program aims to simulate this process mathematically by dividing it into three main modules:
- The initial state: a randomized-phase coherent state.
- The optical fiber channel: modeled using **bosonic Kraus operators**.
- The transmissions and reflections inside the apparatus: for the purpose of this simulation, it suffices to model a single reflection per component and then backtrack it to account for each component that it traverses on its way back to Eve.


### 3.2 Noise Modelling in the Bosonic Channel
The first step in understanding this model is explaining the choice of the initial state: a randomized-phase coherent state. Mathematically, it can be written as

```math
\rho_{\text{PR}}=\frac{1}{2\pi}\int_{0}^{2\pi}|\sqrt{\mu}e^{i\phi}\rangle\langle\sqrt{\mu}e^{i\phi}|\,d\phi.
```

Those expressions inside the bra-kets represent coherent states (with $`\alpha=\sqrt{\mu}`$) with phase factor depending on $`\phi`$. Their expression:

```math
|\sqrt{\mu}e^{i\phi}\rangle=e^{-\mu/2}\sum_{n=0}^{\infty} \frac{\mu^{n/2}e^{in\phi}}{\sqrt{n!}}|n\rangle,
```

can be substituted inside the integral, leading to

```math
\rho_{\text{PR}}=e^{-\mu/2}e^{-\mu/2}\sum_{n,m=0}^{\infty}\frac{\mu^{\frac{n+m}{2}}}{\sqrt{n!\,m!}}\left[\frac{1}{2\pi}\int_0^{2\pi}e^{i(n-m)\phi}\,d\phi\right] |n\rangle\langle m|.
```

It is a known result that the integral in the above expression is exactly $`\delta_{n,m}`$, which transforms the whole series into

```math
\rho_{\text{PR}}=e^{-\mu}\sum_{n=0}^{\infty}\frac{\mu^n}{n!}|n\rangle \langle n|= \sum_{n=0}^{\infty}e^{-\mu}\frac{\mu^n}{n!}|n\rangle \langle n |.
```

Someone used to statistics will immediately notice the coefficient of that sum is no other than the Poisson distribution probability:

```math
P(n)=\frac{e^{-\mu}\mu^n}{n!},
```

causing our final expression to be

```math
\rho_{\text{PR}}=\sum_{n=0}^{\infty}P(n)|n\rangle \langle n|.
```

It is crucial to understand this expression. Instead of a coherent state, which can be quite cumbersome to work with in some contexts due to its coherences, this is a mixed state, which represents a **statistical mixture** of Fock states. Also, $`\rho_{\text{PR}}`$ is a **diagonal matrix** in the Fock basis, which means working with it is much simpler.

The optical fiber through which this beam of light arrives to the QKD apparatus also needs to be modelled. In this case, this is done by using bosonic Kraus operators. These operators are obtained as follows.

The general physical model used to describe the loss of photons to the environment is a Beam Splitter which causes the following evolution on a creation operator

```math
U_{\eta}a^{\dagger}U_{\eta}^{\dagger}=\sqrt{\eta}a^{\dagger}+\sqrt{1-\eta}e^{\dagger}
```

where $`U_\eta`$ is the evolution operator, $`a^\dagger`$ represents the creation operator for the signal optic mode, and $`e^\dagger`$ represents the creation operator for the environment optic mode. Clearly this equation implies the action of the Beam Splitter is to "divide" the photons between the signal and the environment (loss) depending on transmissivity $`\eta`$.

The initial state has all its photons in the signal mode, thus $`|n\rangle_S\otimes |0\rangle_E`$. Let us see what happens when the Beam Splitter is applied:

```math
U_{\eta}|n \rangle_S |0\rangle_E=\sum_{l=0}^n \binom{n}{l}^{1/2}\eta^{\frac{n-l}{2}}(1-\eta)^{l/2}|n-l \rangle_S | l \rangle_E
```

Where $`l`$ is the number of photons lost to the environment. To arrive to this expression one needs to consider three things:
- The evolution operator $`U_\eta`$ acts on the joint Hilbert space $`\mathcal{H}_S \otimes \mathcal{H}_E`$.
- The expression $`a^\dagger`$ is shorthand for $`a^\dagger \otimes I_E`$. The same applies to $`e^\dagger`$.
- The behaviour of the creation operator is $`(a^\dagger)^k|0\rangle=\sqrt{k!}\,|k\rangle`$.

In this context, Kraus operators are defined as

```math
K_l=\langle l |_E U_\eta |0 \rangle_E,
```

which physically corresponds to the event "after going through the channel, $`l`$ photons are lost to the environment". Note that $`K_l`$ is an operator (it describes an amplitude, not a probability): the probability of that event appears when it acts on the state as $`K_l \rho K_l^\dagger`$. Obviously this operator only works on $`\mathcal{H}_S`$.
Applying it on the initial Fock state $`|n\rangle`$:

```math
K_l |n\rangle = \sqrt{\binom{n}{l}}\,\eta^{\frac{n-l}{2}}(1-\eta)^{\frac{l}{2}}|n-l\rangle_S \quad \text{for } n \geq l, \quad 0 \text{ otherwise.}
```

This in operator form is written as

```math
K_l=\sum_{n=l}^\infty \sqrt{\binom{n}{l}}\,\eta^{\frac{n-l}{2}}(1-\eta)^{\frac{l}{2}}|n-l\rangle_S\langle n|_S
```

Finally, we have arrived to the operator form.
To represent the channel's action on our initial state $`\rho`$, the formula is

```math
\varepsilon_\eta(\rho)=\sum_{l=0}^{\infty}K_l \rho K_l^\dagger.
```

Substituting all previous expression one arrives to the result:

```math
\varepsilon_\eta(\rho)=\sum_{m,n=0}^\infty \rho_{mn}\sum_{l=0}^{\min(m,n)}\sqrt{\binom{m}{l}\binom{n}{l}}\,\eta^{\frac{m+n}{2}-l}(1-\eta)^l |m-l\rangle_S \langle n-l|_S.
```

As previously derived, in the case of our initial state $`m=n`$ and thus

```math
\varepsilon_\eta (\rho)=\sum_{n=0}^\infty \rho_n \sum_{l=0}^n \binom{n}{l}\eta^{n-l}(1-\eta)^l|n-l\rangle_S \langle n-l|_S.
```

This is the final model of the channel that is implemented in this simulation.

Finally, one needs to model the interior of the QKD device. Nevertheless, this is quite simple with the previously derived tools: each of the different components located within the QKD apparatus can be modelled to behave similarly to a Beam Splitter: some photons will pass through while the others will be reflected. Thus, by using the previous "channel model" we can describe the behaviour of the interaction between our beam of light and each component in a simple fashion.


### 3.3 Conclusion

The model is now finished and ready. Each part of the physical phenomenon has been mathematically described and the program now produces a graph with the intensities of the different reflections in each of the components. These reflections carry information about the component's location (based on how much time the light beam takes to go back to the source) and state (based on how the reflectivity changes).

As an example, let us execute the simulation for this set of components:

```python
components_list = [
    [1, 0.8, 0.005, 0.96],
    [2, 1.9, 0.015, 0.92],
    [3, 3.4, 0.030, 0.88],
    [4, 5.1, 0.008, 0.94],
    [5, 7.0, 0.250, 0.70],
]
```

The resulting reflection graph is:

![Reflected light vs time](Figure_1_comp4_refl0.008.png)
**Figure 1: Reflected light vs time**.

Please note the y-axis is the expectation value of the number of photons in the returning state times the total coefficient that affected the light (i.e. the multiplication of all the transmissivities and reflectivities of the components and channels it had to go through). The reason behind this design is that, after each channel/component, the state is normalized which does not allow to see how it is physically affected. Thus keeping the coefficient to account for all those interactions.

Now, if you change one of the reflectivities, for example if you change component 4 to be `[4, 5.1, 0.08, 0.74]` this will be reflected in the final graph:

![Reflected light vs time2](Figure_2_comp4_refl0.08.png)
**Figure 2: Reflected light vs time change in component 4**.

The fourth reflection (corresponding to the fourth component) clearly varies with respect to its original value. This allows the person performing the Trojan Horse Attack to see that the apparatus is changing its configuration, for example meaning that component 4 is a phase modulator and it has changed the phase it is encoding, providing valuable information.

---

## 4. Implementation and Execution

The program is organized in the following blocks, all contained in `src/trojan_horse_attack/attack_simulation.py`:

### 4.1 Initial state

* `initial_state_random_phase(truncate, intensity)` builds the state $`\rho=\sum_n p_n\,|n\rangle\langle n|`$, where $`p_n`$ is the Poisson probability mass function with mean `intensity`.
* The Fock space is truncated at `truncate`, so the Hilbert space dimension is `truncate + 1`.
* It returns the density matrix, the dimension and the list of probabilities.

### 4.2 Loss channel

* `channel(dim, rho_n, transmitivity)` applies a binomial loss channel to a state diagonal in the Fock basis: each $`|n\rangle`$ becomes a mixture of $`|n-l\rangle`$ with weight $`\binom{n}{l}\,T^{\,n-l}(1-T)^{l}`$.
* `fock_probs(rho)` extracts the diagonal $`P(n)=\langle n|\rho|n\rangle`$, clips negative values and renormalizes to correct small numerical deviations.

### 4.3 Apparatus circuit

* Each component is described by `[position, distance inside apparatus (m), reflectivity, transmissivity]`.
* `component_in_circuit(state, reflectivity, transmitivity, isreturn)` returns the reflected and transmitted states (forward path) or only the transmitted state (return path).
* `circuit(components, initial_state)` propagates the state through every component. At each one, the reflected part is sent back through the preceding components and the transmitted part continues forward.

### 4.4 Return path

* `return_travel(components, component_number, state, coef)` recursively applies the transmission channel of every preceding component until the state exits the apparatus.
* It returns the exit state together with the accumulated coefficient $`R\cdot\prod T_i`$ of that path.

### 4.5 Arrival times and echo amplitude

* `calculate_distance(fiber_length, components)` assigns to each echo the round-trip distance $`2\,(L_{\text{fiber}}+d_{\text{component}})`$. The internal distances are a design choice of the simulation, since in a real setting they would be unknown.
* The arrival time is the distance divided by the speed of light in the fiber.
* The total coefficient of each echo is multiplied by $`T_{\text{fiber}}^2`$ to account for the forward and backward fiber trips.
* The echo amplitude is $`\langle\hat n\rangle\cdot c_{\text{total}}`$, with $`\langle\hat n\rangle`$ computed with `photon_expectation(rho, truncate)`.

### 4.6 Output

The program shows a plot of the echo amplitude (logarithmic scale) versus arrival time. A positive floor below the smallest echo is chosen automatically for the log axis and drawn as a dashed line.

### 4.7 Main parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `truncate` | 12 | Maximum photon number kept in the Fock space |
| `intensity` | 0.1 | Mean photon number of the probe pulse |
| `fiber_length` | 20 | Fiber length between Eve and the apparatus |
| `transmitivity_fiber` | 0.95 | Transmissivity of the fiber in one direction |
| `speed_fiber` | 204218000 m/s | Light propagation speed in the fiber |
| `components_list` | 5 components | Position, internal distance, reflectivity and transmissivity of each component |

Default components used in the script:

| Position | Distance (m) | Reflectivity | Transmissivity |
|----------|--------------|--------------|----------------|
| 1 | 0.8 | 0.005 | 0.96 |
| 2 | 1.9 | 0.015 | 0.92 |
| 3 | 3.4 | 0.030 | 0.88 |
| 4 | 5.1 | 0.008 | 0.94 |
| 5 | 7.0 | 0.250 | 0.70 |

---

## 5. Testing

Install the development dependencies and run the test suite:

```bash
pip install -e ".[dev]"
pytest -v
```

The suite (6 tests, all in `tests/test_simulation.py`) covers:

* **Initial state (2 tests):** the density matrix is a `qutip.Qobj` with trace 1, the photon number is non-negative, and the list of probabilities has length `truncate + 1`; for zero intensity all the probability lies in $`|0\rangle\langle 0|`$.
* **Loss channel (1 test):** a channel with transmissivity 1 leaves the Fock probabilities unchanged, a channel with transmissivity 0 sends all the probability to $`|0\rangle\langle 0|`$, and the trace is preserved in both cases.
* **Component behaviour (1 test):** `component_in_circuit` returns a single state on the return path and a tuple (reflected, transmitted) on the forward path.
* **Circuit (1 test):** for a single component, `circuit` returns one echo whose total coefficient equals the reflectivity of that component.
* **Distances (1 test):** `calculate_distance` returns the round-trip distance $`2\,(L_{\text{fiber}}+d_{\text{component}})`$ for each component.

The tests run automatically on every push and pull request through GitHub Actions (`.github/workflows/tests.yml`).

---

## 6. References

### Primary Papers & Textbooks
1. **Vakhitov, A., Makarov, V., & Hjelme, D. R. (2001).** Large pulse attack as a method of conventional optical eavesdropping in quantum cryptography. *Journal of Modern Optics*, 48(13), 2023–2038.
2. **Gisin, N., Fasel, S., Kraus, B., Zbinden, H., & Ribordy, G. (2006).** Trojan-horse attacks on quantum-key-distribution systems. *Physical Review A*, 73, 022320.
3. **Lucamarini, M., Choi, I., Ward, M. B., Dynes, J. F., Yuan, Z. L., & Shields, A. J. (2015).** Practical security bounds against the Trojan-horse attack in quantum key distribution. *Physical Review X*, 5, 031030.
4. **Bennett, C. H., & Brassard, G. (1984).** Quantum cryptography: Public key distribution and coin tossing. *Proceedings of IEEE International Conference on Computers, Systems and Signal Processing*, Bangalore, India, pp. 175–179.
5. **Nielsen, M. A., & Chuang, I. L. (2010).** *Quantum Computation and Quantum Information* (10th Anniversary ed.). Cambridge University Press.
   DOI: [10.1017/CBO9780511976667](https://doi.org/10.1017/CBO9780511976667)

### Software
6. **Johansson, J. R., Nation, P. D., & Nori, F. (2012, 2013).** QuTiP: An open-source Python framework for the dynamics of open quantum systems / QuTiP 2. *Computer Physics Communications*, 183, 1760 and 184, 1234.
7. **QuTiP Documentation.** Available at: [qutip.org](https://qutip.org/)

## License

The code in this repository is licensed under the [MIT License](LICENSE).
The written content and mathematical derivations in this README are licensed
under [CC BY 4.0](LICENSE-DOC) (see also the
[license summary](https://creativecommons.org/licenses/by/4.0/)) —
you are free to share and adapt them, provided you give appropriate credit
with a link back to this repository.