"""Analytic market cases for the new day-ahead interface."""

from dataclasses import replace
import unittest
from unittest import mock

import numpy as np

from local_da_contracts import (DayAheadInput, GATEWAY_IMPORT_LIMIT_MW, Generator,
                                RadialNetwork, StorageBid, StorageUnit, condenser,
                                validate_day)
from local_da_accounting import ac_replay, physical_audit, settle_day
from local_da_clearing import (ClearingModel, choose_directions, clear_day,
                               price_retry_needed, qualification_label)


def small_day(periods=2, *, storage=True):
    units = (StorageUnit("ESS", 0, energy_mwh=1, eta_charge=1, eta_discharge=1,
                         degradation_cny_mwh=10),) if storage else ()
    bids = {unit.name: StorageBid(np.full(periods, .4), np.full(periods, .4),
                                 np.full(periods, 50.), np.full(periods, 100.)) for unit in units}
    return DayAheadInput(RadialNetwork(1, 0, (), np.array([]), np.array([])),
                         np.ones((periods, 1)), np.zeros((periods, 1)),
                         np.resize([20., 200.], periods), units, (), bids, 0, 600,
                         terminal_soc_equal=True)


class ContractTests(unittest.TestCase):
    def test_network_band_is_the_research_band(self):
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        self.assertEqual((net.voltage_min, net.voltage_max), (0.93, 1.07))

    def test_slack_voltage_defaults_to_one_pu(self):
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        self.assertEqual(net.slack_vm_pu, 1.)

    def test_the_gateway_import_limit_is_a_contract_default(self):
        """The cap belongs to the market's gateway, so a day carries it unasked.

        It only changes anything while it sits below the benchmark's own
        coincident peak: above that the cheapest marginal source is always the
        external purchase, a storage quote cannot reach a price, and the fleet
        is a price taker. That ordering is the assumption, so it is what the
        test holds.
        """
        self.assertEqual(small_day().import_limit_mw, GATEWAY_IMPORT_LIMIT_MW)
        self.assertLess(GATEWAY_IMPORT_LIMIT_MW, 3.715)

    def test_slack_voltage_outside_the_band_is_refused(self):
        day = small_day()
        for value in [1.08, .90]:
            with self.assertRaises(ValueError):
                validate_day(replace(day, network=replace(day.network, slack_vm_pu=value)))

    def test_shunt_must_name_a_finite_bus_inside_the_network(self):
        day = small_day()
        for shunt in [(1, .5), (0.0, .5), (0, np.nan), (0, .5, 1)]:
            with self.assertRaises(ValueError):
                validate_day(replace(day, network=replace(day.network, shunts=(shunt,))))

    def test_explicit_quantity_and_price_bounds(self):
        day = small_day()
        for bid in [replace(day.bids["ESS"], charge_quantity_mw=np.full(2, .401)),
                    replace(day.bids["ESS"], charge_price_cny_mwh=np.array([0., np.nan])),
                    replace(day.bids["ESS"], discharge_price_cny_mwh=np.full(2, 601))]:
            with self.assertRaises(ValueError):
                validate_day(replace(day, bids={"ESS": bid}))

    def test_only_a_priced_stall_with_a_point_is_retried(self):
        from gurobipy import GRB
        stalled = dict(prices=True, exact=False, status=GRB.SUBOPTIMAL,
                       solution_count=1)
        self.assertTrue(price_retry_needed(**stalled))
        # Nothing to re-optimize from, a certificate already reached, and the
        # dispatch's own binary model are not stalls of the pricing solve.
        for change in ({"solution_count": 0}, {"status": GRB.OPTIMAL},
                       {"exact": True}, {"prices": False}):
            self.assertFalse(price_retry_needed(**{**stalled, **change}))

    def test_an_idle_period_can_close_both_legs(self):
        # The pricing construction closes both legs where the award used
        # neither, so the price is the award's own marginal price.
        direction, idle = choose_directions(
            {"charge": {"ESS": np.array([0., .2, 0.])},
             "discharge": {"ESS": np.array([0., 0., .2])}}, idle_direction=0)
        np.testing.assert_array_equal(direction["ESS"], [0, 1, -1])
        np.testing.assert_array_equal(idle["ESS"], [True, False, False])

    def test_soc_and_invalid_radial_network_rejected(self):
        day = small_day()
        with self.assertRaises(ValueError):
            validate_day(replace(day, storage=(replace(day.storage[0], soc_initial=1.1),)))
        with self.assertRaises(ValueError):
            validate_day(replace(day, network=RadialNetwork(2, 0, ((1, 0),),
                                                          np.array([.01]), np.array([.02])),
                                 active_load_mw=np.ones((2, 2)), reactive_load_mvar=np.zeros((2, 2))))


class SolverTests(unittest.TestCase):
    def test_quantity_price_sign_dual_units_and_own_payoff(self):
        day = small_day()
        result = clear_day(day, seconds=15)
        self.assertTrue(result["qualified_for_settlement"], result)
        # The dispatch carries one binary per unit and period; the pricing model
        # that reads the duals must stay continuous.
        self.assertGreater(result["dispatch"]["declared_binary_variables"], 0)
        self.assertEqual(result["pricing"]["declared_integer_variables"], 0)
        self.assertFalse(result["pricing"]["price_retried"])
        np.testing.assert_allclose(result["pricing"]["charge"]["ESS"], [.4, 0], atol=1e-6)
        np.testing.assert_allclose(result["pricing"]["discharge"]["ESS"], [0, .4], atol=1e-6)
        np.testing.assert_allclose(result["pricing"]["lmp_cny_mwh"][:, 0], [20, 200], atol=1e-6)
        # Import, the two quoted legs, and the wear the settlement charges.
        expected = .25 * (20 * 1.4 + 200 * .6 + 100 * .4 - 50 * .4 + 10 * (.4 + .4))
        self.assertAlmostEqual(result["pricing"]["clearing_objective"], expected, places=5)
        ledger = settle_day(day, result, inventory_price_cny_mwh=200)
        self.assertAlmostEqual(ledger["units"]["ESS"]["net_cash_cny"], 18., places=5)
        self.assertAlmostEqual(ledger["units"]["ESS"]["degradation_cny"], 2., places=5)
        self.assertAlmostEqual(ledger["units"]["ESS"]["economic_payoff_cny"], 16., places=5)
        self.assertAlmostEqual(ledger["operator_residual_cny"], 0., places=5)

    def test_explicit_complementarity_blocks_same_period_cycle(self):
        day = small_day(periods=1)
        unit = replace(day.storage[0], eta_charge=.92, eta_discharge=.92)
        bid = StorageBid(np.array([.4]), np.array([.4]), np.array([600.]), np.array([0.]))
        day = replace(day, storage=(unit,), bids={"ESS": bid})
        model = ClearingModel(day, exact=True, seconds=15)
        try:
            result = model.solve()
        finally:
            model.close()
        self.assertTrue(result["optimal"])
        self.assertLess(abs(result["charge"]["ESS"][0]), 1e-6)
        self.assertLess(abs(result["discharge"]["ESS"][0]), 1e-6)
        self.assertEqual(result["declared_binary_variables"], 1)

    def test_a_quote_that_pays_both_ways_still_clears(self):
        # A spread on both legs makes the relaxation want simultaneous charge
        # and discharge; the disjunction is what removes it, and the window must
        # still certify rather than spend its limit looking for a feasible point.
        day = small_day(periods=1)
        bid = StorageBid(np.array([.4]), np.array([.4]), np.array([61.]), np.array([153.]))
        day = replace(day, bids={"ESS": bid})
        model = ClearingModel(day, exact=True, seconds=60)
        try:
            result = model.solve()
        finally:
            model.close()
        self.assertTrue(result["optimal"], result)
        self.assertLess(result["charge"]["ESS"][0] * result["discharge"]["ESS"][0], 1e-12)

    def test_four_independent_units_and_zero_quantity(self):
        day = small_day()
        units = tuple(replace(day.storage[0], name=f"ESS{i}") for i in range(4))
        bids = {u.name: day.bids["ESS"] for u in units}
        bids["ESS0"] = replace(day.bids["ESS"], charge_quantity_mw=np.zeros(2),
                               discharge_quantity_mw=np.zeros(2))
        day = replace(day, storage=units, bids=bids)
        result = clear_day(day, seconds=15)
        self.assertTrue(result["qualified_for_settlement"])
        ledger = settle_day(day, result, inventory_price_cny_mwh=200)
        self.assertEqual(set(ledger["units"]), set(bids))
        self.assertAlmostEqual(ledger["units"]["ESS0"]["economic_payoff_cny"], 0., places=6)
        self.assertTrue(all(ledger["units"][f"ESS{i}"]["economic_payoff_cny"] > 0 for i in [1, 2, 3]))

    def test_cleared_slack_voltage_follows_the_declaration(self):
        day = small_day(storage=False)
        day = replace(day, network=replace(day.network, slack_vm_pu=1.04))
        result = clear_day(day, seconds=15)
        np.testing.assert_allclose(np.sqrt(result["dispatch"]["voltage_sq"]), 1.04, atol=1e-9)

    def test_infeasible_load_has_no_price_or_settlement_fallback(self):
        day = small_day(storage=False)
        day = replace(day, import_limit_mw=0, import_emergency_mw=0)
        result = clear_day(day, seconds=15)
        self.assertFalse(result["qualified_for_settlement"])
        self.assertNotIn("pricing", result)
        with self.assertRaisesRegex(ValueError, "Unqualified"):
            settle_day(day, result, inventory_price_cny_mwh=100)

    def test_emergency_import_is_a_dearer_tranche_above_the_scheduled_cap(self):
        # The tranche is declared capacity, not a relaxation of the cap: it is
        # used only once the scheduled import is full, and it carries its own
        # premium over the external price.
        day = replace(small_day(storage=False), import_limit_mw=.6,
                      import_emergency_mw=1.)
        result = clear_day(day, seconds=15)
        np.testing.assert_allclose(result["pricing"]["pcc_mw"], [1., 1.], atol=1e-6)
        np.testing.assert_allclose(result["pricing"]["pcc_emergency_mw"], [.4, .4], atol=1e-6)
        self.assertAlmostEqual(result["pricing"]["clearing_objective"],
                               .25 * (20. * 1. + 200. * 1. + 250. * .8), places=5)
        uncapped = clear_day(replace(day, import_limit_mw=None), seconds=15)
        self.assertLess(float(uncapped["pricing"]["pcc_emergency_mw"].max()), 1e-6)

    def test_generation_is_curtailable_and_cash_is_included(self):
        day = small_day(storage=False)
        generator = Generator("PV", 0, np.full(2, 2.), offer_cny_mwh=40.)
        day = replace(day, generators=(generator,), export_limit_mw=0,
                      external_price_cny_mwh=np.full(2, 200.))
        result = clear_day(day, seconds=15)
        self.assertTrue(result["qualified_for_settlement"])
        np.testing.assert_allclose(result["pricing"]["generation"]["PV"], 1, atol=1e-6)
        ledger = settle_day(day, result, inventory_price_cny_mwh=0)
        self.assertAlmostEqual(ledger["generators"]["PV"]["curtailment_mwh"], .5, places=5)
        self.assertAlmostEqual(ledger["generator_payment_cny"], 20., places=4)
        self.assertAlmostEqual(ledger["consumer_payment_cny"], 20., places=4)
        self.assertAlmostEqual(ledger["operator_residual_cny"], 0., places=4)

    def test_initial_inventory_is_not_free_cash_profit(self):
        day = small_day(periods=1)
        bid = StorageBid(np.array([0.]), np.array([.4]), np.array([0.]), np.array([0.]))
        day = replace(day, external_price_cny_mwh=np.array([100.]),
                      terminal_soc_equal=False, bids={"ESS": bid})
        result = clear_day(day, seconds=15)
        self.assertTrue(result["qualified_for_settlement"])
        ledger = settle_day(day, result, inventory_price_cny_mwh=100.)
        unit = ledger["units"]["ESS"]
        self.assertAlmostEqual(unit["net_cash_cny"], 10., places=5)
        self.assertAlmostEqual(unit["inventory_value_cny"], -10., places=5)
        self.assertAlmostEqual(unit["economic_payoff_cny"], -1., places=5)

    def test_quantity_and_discharge_quote_change_the_award(self):
        day = small_day()
        for bid in [replace(day.bids["ESS"], charge_quantity_mw=np.full(2, .2)),
                    replace(day.bids["ESS"], discharge_price_cny_mwh=np.full(2, 600.))]:
            candidate = replace(day, bids={"ESS": bid})
            result = clear_day(candidate, seconds=15)
            self.assertTrue(result["qualified_for_settlement"], result)
            charge = result["pricing"]["charge"]["ESS"]
            expected = .2 if bid.discharge_price_cny_mwh[0] == 100 else 0
            self.assertAlmostEqual(float(charge.sum()), expected, places=5)

    def test_declared_slack_voltage_passes_both_physical_checks(self):
        day = small_day(storage=False)
        day = replace(day, network=replace(day.network, slack_vm_pu=1.02))
        result = clear_day(day, seconds=15)
        self.assertTrue(result["physical_audit"]["passed"], result["physical_audit"])
        self.assertTrue(result["ac_replay"]["passed"], result["ac_replay"])

    def test_fixed_compensation_raises_the_cleared_voltage(self):
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        day = replace(small_day(storage=False), network=net,
                      active_load_mw=np.array([[0., .5], [0., .5]]),
                      reactive_load_mvar=np.array([[0., .1], [0., .1]]))
        uncompensated = clear_day(day, seconds=15)["dispatch"]
        compensated = clear_day(replace(day, network=replace(net, shunts=((1, .1),))),
                                seconds=15)["dispatch"]
        self.assertGreater(compensated["voltage_sq"][0, 1], uncompensated["voltage_sq"][0, 1])
        self.assertLess(compensated["qcc_mvar"][0], uncompensated["qcc_mvar"][0])

    def test_declared_reactive_capability_relieves_the_slack_and_holds_its_limit(self):
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        day = replace(small_day(storage=False), network=net,
                      active_load_mw=np.array([[0., .5], [0., .5]]),
                      reactive_load_mvar=np.array([[0., .1], [0., .1]]))
        bare = clear_day(day, seconds=15)["dispatch"]
        generator = Generator("G", 1, np.full(2, .5), reactive_limit_mvar=.2)
        capable = clear_day(replace(day, generators=(generator,)), seconds=15)["dispatch"]
        self.assertGreater(capable["voltage_sq"][0, 1], bare["voltage_sq"][0, 1])
        self.assertLess(capable["qcc_mvar"][0], bare["qcc_mvar"][0])
        self.assertLessEqual(float(np.abs(capable["generator_q"]["G"]).max()), .2 + 1e-6)

    def test_a_condenser_relieves_the_sag_without_active_output(self):
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        day = replace(small_day(storage=False), network=net,
                      active_load_mw=np.array([[0., .5], [0., .5]]),
                      reactive_load_mvar=np.array([[0., .1], [0., .1]]))
        bare = clear_day(day, seconds=15)["dispatch"]
        unit = condenser(1, .2, 2)
        capable = clear_day(replace(day, generators=(unit,)), seconds=15)["dispatch"]
        self.assertGreater(capable["voltage_sq"][0, 1], bare["voltage_sq"][0, 1])
        self.assertLessEqual(float(np.abs(capable["generation"]["SC1"]).max()), 1e-9)
        self.assertLessEqual(float(np.abs(capable["generator_q"]["SC1"]).max()), .2 + 1e-6)

    def test_declared_storage_energy_caps_the_throughput(self):
        day = small_day()
        tight = replace(day, storage=(replace(day.storage[0], energy_mwh=.2),))
        loose = replace(day, storage=(replace(day.storage[0], energy_mwh=2.),))
        tight_charge = float(clear_day(tight, seconds=15)["dispatch"]["charge"]["ESS"].sum())
        loose_charge = float(clear_day(loose, seconds=15)["dispatch"]["charge"]["ESS"].sum())
        self.assertLess(tight_charge, loose_charge)

    def test_native_q_network_losses_and_nonlinear_ac_replay(self):
        day = small_day(storage=False)
        net = RadialNetwork(2, 0, ((0, 1),), np.array([.01]), np.array([.02]))
        day = replace(day, network=net, active_load_mw=np.array([[0., .5], [0., .6]]),
                      reactive_load_mvar=np.array([[0., .1], [0., .15]]))
        result = clear_day(day, seconds=15)
        self.assertTrue(result["qualified_for_settlement"], result)
        self.assertGreater(result["pricing"]["pcc_mw"][0], .5)
        self.assertGreater(result["pricing"]["lmp_cny_mwh"][0, 1], 20)
        self.assertTrue(ac_replay(day, result["pricing"])["passed"])
        mutated = dict(result["pricing"])
        mutated["qcc_mvar"] = result["pricing"]["qcc_mvar"] + .1
        self.assertFalse(physical_audit(day, mutated)["passed"])


class QualificationLabelTests(unittest.TestCase):
    @staticmethod
    def probe(smooth, bracket):
        return {"period": 1, "bus": 0, "epsilon_mw": 1e-4, "dual_cny_mwh": 100.,
                "left_cny_mwh": 90., "right_cny_mwh": 120.,
                "smooth_pass": smooth, "subgradient_bracket": bracket}

    def test_smooth_probes_label_a_smooth_derivative(self):
        probes = [self.probe(True, True), self.probe(True, True)]
        self.assertEqual(qualification_label(probes), "SMOOTH_PASS")

    def test_a_bracketed_corner_is_labelled_a_corner(self):
        probes = [self.probe(True, True), self.probe(False, True)]
        self.assertEqual(qualification_label(probes), "SUBGRADIENT_PASS")

    def test_one_probe_outside_its_bracket_fails_the_day(self):
        probes = [self.probe(True, True), self.probe(False, False)]
        self.assertEqual(qualification_label(probes), "NONSMOOTH_OR_FAILED")

    def test_no_probes_is_untested(self):
        self.assertEqual(qualification_label([]), "NOT_TESTED")

    def test_a_bracketed_corner_qualifies_once_the_physical_audits_pass(self):
        corner = self.probe(False, True)
        with mock.patch("local_da_clearing.probe_prices", return_value=[corner]):
            result = clear_day(small_day(), seconds=15)
        self.assertEqual(result["price_qualification"], "SUBGRADIENT_PASS")
        self.assertTrue(result["qualified_for_settlement"], result)


if __name__ == "__main__":
    unittest.main()
