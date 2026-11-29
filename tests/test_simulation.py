import numpy as np
import pytest
import qutip as qt


from trojan_horse_attack.attack_simulation import (
    calculate_distance,
    channel,
    circuit,
    component_in_circuit,
    initial_state_random_phase,
)


def test_initial_state_trace_and_lengths():
    truncate = 10
    rho, n_photons, prob_list = initial_state_random_phase(truncate, 0.5)

    assert isinstance(
        rho, qt.Qobj
    )  # checks whether the returning object is indeed a qt.Qobj
    assert np.isclose(rho.tr(), 1.0, atol=1e-12)  # checks if the trace is preserved
    assert isinstance(n_photons, (int, float, np.number))
    assert n_photons >= 0
    assert len(prob_list) == truncate + 1


def test_initial_state_zero_intensity():
    truncate = 8
    _rho, _n_photons, prob_list = initial_state_random_phase(truncate, 0.0)

    # for intensity=0 all the probability should be in state |0><0| (no photons) and none in the other states
    assert np.isclose(prob_list[0], 1.0, atol=1e-12)
    assert np.allclose(prob_list[1:], 0.0, atol=1e-12)


def test_channel_unit_and_zero_transmitivity_and_trace():
    dim = 10
    _rho, _n_photons, prob_list = initial_state_random_phase(dim - 1, 0.4)

    out_full = channel(
        dim, prob_list, 1.0
    )  # physically, the state should go trhough this channel with no change
    assert isinstance(out_full, qt.Qobj)
    assert np.isclose(out_full.tr(), 1.0, atol=1e-12)  # the trace is preserved
    assert np.allclose(
        np.real(np.diag(out_full.full())), prob_list, atol=1e-12
    )  # the probabilities for each state remains the same

    out_zero = channel(
        dim, prob_list, 0.0
    )  # the state should not go through the channel
    assert isinstance(out_zero, qt.Qobj)
    assert np.isclose(out_zero.tr(), 1.0, atol=1e-12)
    # the only state that goes through this channel is |0><0|
    assert np.isclose(np.real(np.diag(out_zero.full()))[0], 1.0, atol=1e-12)


def test_component_in_circuit_return_types():
    _rho, _n_photons, prob_list = initial_state_random_phase(8, 0.2)
    state = channel(len(prob_list), prob_list, 0.9)

    ret_true = component_in_circuit(state, 0.05, 0.9, isreturn=True)
    assert isinstance(ret_true, qt.Qobj)  # only one object should be returned

    ret_false = component_in_circuit(state, 0.05, 0.9, isreturn=False)
    assert isinstance(ret_false, tuple)  # two objects must be returned
    assert len(ret_false) == 2
    assert isinstance(ret_false[0], qt.Qobj)
    assert isinstance(ret_false[1], qt.Qobj)


def test_circuit_single_component():
    _rho, _n_photons, prob_list = initial_state_random_phase(8, 0.2)
    state = channel(len(prob_list), prob_list, 0.95)

    refl = 0.02
    components = [[1, 1.5, refl, 0.90]]
    results = circuit(components, state)
    # for a single component, circuit only returns 1 tuple with the reflected state and the corresponding coefficient
    assert len(results) == 1
    exit_state, total_coeff = results[0]
    assert isinstance(exit_state, qt.Qobj)  # the exist state must be a qt.Obj
    assert np.isclose(
        total_coeff, refl, atol=1e-12
    )  # for a single component, the reflectivity is the total_coeff


def test_calculate_distance():
    fiber_length = 20.0
    components = [[1, 1.0, 0.01, 0.95], [2, 2.5, 0.05, 0.90]]

    dists = calculate_distance(fiber_length, components)
    assert dists == [42.0, 45.0]
