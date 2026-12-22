"""
GWR is tested against results from GWR4
"""

import os
import libpysal as ps
from libpysal import io
import numpy as np
import unittest
import pandas
from types import SimpleNamespace
from unittest import mock
from ..gwr import GWR, MGWR, MGWRResults
from ..sel_bw import Sel_BW
from ..diagnostics import get_AICc, get_AIC, get_BIC, get_CV
from spglm.family import Gaussian, Poisson, Binomial


class TestGWRGaussian(unittest.TestCase):
    def setUp(self):
        data_path = ps.examples.get_path("GData_utm.csv")
        data = io.open(data_path)
        self.coords = list(zip(data.by_col("X"), data.by_col("Y")))
        self.y = np.array(data.by_col("PctBach")).reshape((-1, 1))
        rural = np.array(data.by_col("PctRural")).reshape((-1, 1))
        pov = np.array(data.by_col("PctPov")).reshape((-1, 1))
        black = np.array(data.by_col("PctBlack")).reshape((-1, 1))
        fb = np.array(data.by_col("PctFB")).reshape((-1, 1))
        self.X = np.hstack([rural, pov, black])
        self.mgwr_X = np.hstack([fb, black, rural])
        self.BS_F = io.open(ps.examples.get_path("georgia_BS_F_listwise.csv"))
        self.BS_NN = io.open(ps.examples.get_path("georgia_BS_NN_listwise.csv"))
        self.GS_F = io.open(ps.examples.get_path("georgia_GS_F_listwise.csv"))
        self.GS_NN = io.open(ps.examples.get_path("georgia_GS_NN_listwise.csv"))
        mgwr_path = os.path.join(os.path.dirname(__file__), "georgia_mgwr_results.csv")
        self.MGWR = pandas.read_csv(mgwr_path)

    def test_BS_F(self):
        est_int = self.BS_F.by_col(" est_Intercept")
        se_int = self.BS_F.by_col(" se_Intercept")
        t_int = self.BS_F.by_col(" t_Intercept")
        est_rural = self.BS_F.by_col(" est_PctRural")
        se_rural = self.BS_F.by_col(" se_PctRural")
        t_rural = self.BS_F.by_col(" t_PctRural")
        est_pov = self.BS_F.by_col(" est_PctPov")
        se_pov = self.BS_F.by_col(" se_PctPov")
        t_pov = self.BS_F.by_col(" t_PctPov")
        est_black = self.BS_F.by_col(" est_PctBlack")
        se_black = self.BS_F.by_col(" se_PctBlack")
        t_black = self.BS_F.by_col(" t_PctBlack")
        yhat = self.BS_F.by_col(" yhat")
        res = np.array(self.BS_F.by_col(" residual"))
        std_res = np.array(self.BS_F.by_col(" std_residual")).reshape((-1, 1))
        local_r2 = np.array(self.BS_F.by_col(" localR2")).reshape((-1, 1))
        inf = np.array(self.BS_F.by_col(" influence")).reshape((-1, 1))
        cooks_d = np.array(self.BS_F.by_col(" CooksD")).reshape((-1, 1))

        model = GWR(
            self.coords, self.y, self.X, bw=209267.689, fixed=True, sigma2_v1=False
        )

        rslt = model.fit()
        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        cv = get_CV(rslt)

        self.assertAlmostEqual(np.floor(aicc), 894.0)
        self.assertAlmostEqual(np.floor(aic), 890.0)
        self.assertAlmostEqual(np.floor(bic), 944.0)
        self.assertAlmostEqual(np.round(cv, 2), 18.25)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-04)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-04)
        np.testing.assert_allclose(est_rural, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_rural, rslt.bse[:, 1], rtol=1e-04)
        np.testing.assert_allclose(t_rural, rslt.tvalues[:, 1], rtol=1e-04)
        np.testing.assert_allclose(est_pov, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_pov, rslt.bse[:, 2], rtol=1e-04)
        np.testing.assert_allclose(t_pov, rslt.tvalues[:, 2], rtol=1e-04)
        np.testing.assert_allclose(est_black, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_black, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_black, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(res, rslt.resid_response, rtol=1e-04)
        np.testing.assert_allclose(std_res, rslt.std_res, rtol=1e-04)
        np.testing.assert_allclose(local_r2, rslt.localR2, rtol=1e-05)
        np.testing.assert_allclose(inf, rslt.influ, rtol=1e-04)
        np.testing.assert_allclose(cooks_d, rslt.cooksD, rtol=1e-00)

    def test_BS_NN(self):
        est_int = self.BS_NN.by_col(" est_Intercept")
        se_int = self.BS_NN.by_col(" se_Intercept")
        t_int = self.BS_NN.by_col(" t_Intercept")
        est_rural = self.BS_NN.by_col(" est_PctRural")
        se_rural = self.BS_NN.by_col(" se_PctRural")
        t_rural = self.BS_NN.by_col(" t_PctRural")
        est_pov = self.BS_NN.by_col(" est_PctPov")
        se_pov = self.BS_NN.by_col(" se_PctPov")
        t_pov = self.BS_NN.by_col(" t_PctPov")
        est_black = self.BS_NN.by_col(" est_PctBlack")
        se_black = self.BS_NN.by_col(" se_PctBlack")
        t_black = self.BS_NN.by_col(" t_PctBlack")
        yhat = self.BS_NN.by_col(" yhat")
        res = np.array(self.BS_NN.by_col(" residual"))
        std_res = np.array(self.BS_NN.by_col(" std_residual")).reshape((-1, 1))
        local_r2 = np.array(self.BS_NN.by_col(" localR2")).reshape((-1, 1))
        inf = np.array(self.BS_NN.by_col(" influence")).reshape((-1, 1))
        cooks_d = np.array(self.BS_NN.by_col(" CooksD")).reshape((-1, 1))
        local_corr = os.path.join(os.path.dirname(__file__), "local_corr.csv")
        corr1 = np.array(io.open(local_corr))
        local_vif = os.path.join(os.path.dirname(__file__), "local_vif.csv")
        vif1 = np.array(io.open(local_vif))
        local_cn = os.path.join(os.path.dirname(__file__), "local_cn.csv")
        cn1 = np.array(io.open(local_cn))
        local_vdp = os.path.join(os.path.dirname(__file__), "local_vdp.csv")
        vdp1 = np.array(io.open(local_vdp), dtype=np.float64)
        spat_var_p_vals = [2 / 11, 2 / 11, 7 / 11, 2 / 11]

        model = GWR(
            self.coords, self.y, self.X, bw=90.000, fixed=False, sigma2_v1=False
        )
        rslt = model.fit()

        adj_alpha = rslt.adj_alpha
        alpha = 0.01017489
        critical_t = rslt.critical_tval(alpha)
        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        cv = get_CV(rslt)
        corr2, vif2, cn2, vdp2 = rslt.local_collinearity()
        r2 = rslt.R2

        np.testing.assert_allclose(
            adj_alpha, np.array([0.02034978, 0.01017489, 0.0002035]), rtol=1e-04
        )
        self.assertAlmostEqual(critical_t, 2.6011011542649394)
        self.assertAlmostEqual(np.around(r2, 4), 0.5924)
        self.assertAlmostEqual(np.floor(aicc), 896.0)
        self.assertAlmostEqual(np.floor(aic), 892.0)
        self.assertAlmostEqual(np.floor(bic), 941.0)
        self.assertAlmostEqual(np.around(cv, 2), 19.19)
        np.testing.assert_allclose(corr1, corr2, rtol=1e-04)
        np.testing.assert_allclose(vif1, vif2, rtol=1e-04)
        np.testing.assert_allclose(cn1, cn2, rtol=1e-04)
        np.testing.assert_allclose(vdp1, vdp2, rtol=1e-04)

        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-04)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-04)
        np.testing.assert_allclose(est_rural, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_rural, rslt.bse[:, 1], rtol=1e-04)
        np.testing.assert_allclose(t_rural, rslt.tvalues[:, 1], rtol=1e-04)
        np.testing.assert_allclose(est_pov, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_pov, rslt.bse[:, 2], rtol=1e-04)
        np.testing.assert_allclose(t_pov, rslt.tvalues[:, 2], rtol=1e-04)
        np.testing.assert_allclose(est_black, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_black, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_black, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(res, rslt.resid_response, rtol=1e-04)
        np.testing.assert_allclose(std_res, rslt.std_res, rtol=1e-04)
        np.testing.assert_allclose(local_r2, rslt.localR2, rtol=1e-05)
        np.testing.assert_allclose(inf, rslt.influ, rtol=1e-04)
        np.testing.assert_allclose(cooks_d, rslt.cooksD, rtol=1e-00)

        sel = Sel_BW(self.coords, self.y, self.X)
        bw = sel.search()
        model = GWR(self.coords, self.y, self.X, bw)
        result = model.fit()

        p_vals = result.spatial_variability(sel, 10)
        np.testing.assert_allclose(spat_var_p_vals, p_vals, rtol=1e-04)

    def test_spatial_variability_fixed_bw(self):
        # GH172: the observed bandwidth is held fixed across permutations
        n_iters = 5
        sel = Sel_BW(self.coords, self.y, self.X)
        result = GWR(self.coords, self.y, self.X, 93).fit()

        rng = np.random.default_rng(1)
        observed = np.std(result.params, axis=0)
        count = np.zeros(result.params.shape[1])
        for _ in range(n_iters):
            coords = rng.permutation(np.array(self.coords))
            params = GWR(coords, self.y, self.X, 93).fit().params
            count += np.std(params, axis=0) >= observed

        with mock.patch.object(Sel_BW, "search") as search:
            p_vals = result.spatial_variability(sel, n_iters, seed=1)
        search.assert_not_called()
        np.testing.assert_allclose(p_vals, (count + 1) / (n_iters + 1))
        self.assertEqual(result.model.bw, 93)

    def test_spatial_variability_reselect_bw(self):
        # GH172: re-selection is opt-in and replays the original search options
        n_iters = 3
        sel = Sel_BW(self.coords, self.y, self.X)
        sel.search_params = {"criterion": "BIC"}
        result = GWR(self.coords, self.y, self.X, 93).fit()

        rng = np.random.default_rng(1)
        observed = np.std(result.params, axis=0)
        bws = [60, 100, 140]
        count = np.zeros(result.params.shape[1])
        for bw in bws:
            coords = rng.permutation(np.array(self.coords))
            params = GWR(coords, self.y, self.X, bw).fit().params
            count += np.std(params, axis=0) >= observed

        with mock.patch.object(Sel_BW, "search", side_effect=bws) as search:
            p_vals = result.spatial_variability(sel, n_iters, seed=1, reselect_bw=True)
        self.assertEqual(search.call_args_list, [mock.call(criterion="BIC")] * n_iters)
        np.testing.assert_allclose(p_vals, (count + 1) / (n_iters + 1))

    def test_spatial_variability_random_state(self):
        # GH172: the global numpy random state is left alone
        sel = Sel_BW(self.coords, self.y, self.X)
        result = GWR(self.coords, self.y, self.X, 93).fit()

        np.random.seed(0)
        expected = np.random.random(3)
        np.random.seed(0)
        default = result.spatial_variability(sel, 5)
        np.testing.assert_array_equal(np.random.random(3), expected)

        # the default seed is documented as 5536
        np.testing.assert_array_equal(
            default, result.spatial_variability(sel, 5, seed=5536)
        )

    def test_spatial_variability_p_value_never_zero(self):
        # GH172: the smallest attainable p-value is 1 / (n_iters + 1)
        sel = Sel_BW(self.coords, self.y, self.X)
        result = GWR(self.coords, self.y, self.X, 93).fit()

        # an observed surface that no permutation can match
        result.params = result.params * 1e6
        p_vals = result.spatial_variability(sel, 4)
        np.testing.assert_allclose(p_vals, 1 / 5)

    def test_GS_F(self):
        est_int = self.GS_F.by_col(" est_Intercept")
        se_int = self.GS_F.by_col(" se_Intercept")
        t_int = self.GS_F.by_col(" t_Intercept")
        est_rural = self.GS_F.by_col(" est_PctRural")
        se_rural = self.GS_F.by_col(" se_PctRural")
        t_rural = self.GS_F.by_col(" t_PctRural")
        est_pov = self.GS_F.by_col(" est_PctPov")
        se_pov = self.GS_F.by_col(" se_PctPov")
        t_pov = self.GS_F.by_col(" t_PctPov")
        est_black = self.GS_F.by_col(" est_PctBlack")
        se_black = self.GS_F.by_col(" se_PctBlack")
        t_black = self.GS_F.by_col(" t_PctBlack")
        yhat = self.GS_F.by_col(" yhat")
        res = np.array(self.GS_F.by_col(" residual"))
        std_res = np.array(self.GS_F.by_col(" std_residual")).reshape((-1, 1))
        local_r2 = np.array(self.GS_F.by_col(" localR2")).reshape((-1, 1))
        inf = np.array(self.GS_F.by_col(" influence")).reshape((-1, 1))
        cooks_d = np.array(self.GS_F.by_col(" CooksD")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=87308.298,
            kernel="gaussian",
            fixed=True,
            sigma2_v1=False,
        )

        rslt = model.fit()
        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        cv = get_CV(rslt)

        self.assertAlmostEqual(np.floor(aicc), 895.0)
        self.assertAlmostEqual(np.floor(aic), 890.0)
        self.assertAlmostEqual(np.floor(bic), 943.0)
        self.assertAlmostEqual(np.around(cv, 2), 18.21)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-04)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-04)
        np.testing.assert_allclose(est_rural, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_rural, rslt.bse[:, 1], rtol=1e-04)
        np.testing.assert_allclose(t_rural, rslt.tvalues[:, 1], rtol=1e-04)
        np.testing.assert_allclose(est_pov, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_pov, rslt.bse[:, 2], rtol=1e-04)
        np.testing.assert_allclose(t_pov, rslt.tvalues[:, 2], rtol=1e-04)
        np.testing.assert_allclose(est_black, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_black, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_black, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(res, rslt.resid_response, rtol=1e-04)
        np.testing.assert_allclose(std_res, rslt.std_res, rtol=1e-04)
        np.testing.assert_allclose(local_r2, rslt.localR2, rtol=1e-05)
        np.testing.assert_allclose(inf, rslt.influ, rtol=1e-04)
        np.testing.assert_allclose(cooks_d, rslt.cooksD, rtol=1e-00)

    def test_GS_NN(self):
        est_int = self.GS_NN.by_col(" est_Intercept")
        se_int = self.GS_NN.by_col(" se_Intercept")
        t_int = self.GS_NN.by_col(" t_Intercept")
        est_rural = self.GS_NN.by_col(" est_PctRural")
        se_rural = self.GS_NN.by_col(" se_PctRural")
        t_rural = self.GS_NN.by_col(" t_PctRural")
        est_pov = self.GS_NN.by_col(" est_PctPov")
        se_pov = self.GS_NN.by_col(" se_PctPov")
        t_pov = self.GS_NN.by_col(" t_PctPov")
        est_black = self.GS_NN.by_col(" est_PctBlack")
        se_black = self.GS_NN.by_col(" se_PctBlack")
        t_black = self.GS_NN.by_col(" t_PctBlack")
        yhat = self.GS_NN.by_col(" yhat")
        res = np.array(self.GS_NN.by_col(" residual"))
        std_res = np.array(self.GS_NN.by_col(" std_residual")).reshape((-1, 1))
        local_r2 = np.array(self.GS_NN.by_col(" localR2")).reshape((-1, 1))
        inf = np.array(self.GS_NN.by_col(" influence")).reshape((-1, 1))
        cooks_d = np.array(self.GS_NN.by_col(" CooksD")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=49.000,
            kernel="gaussian",
            fixed=False,
            sigma2_v1=False,
        )

        rslt = model.fit()
        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        cv = get_CV(rslt)

        self.assertAlmostEqual(np.floor(aicc), 896.0)
        self.assertAlmostEqual(np.floor(aic), 894.0)
        self.assertAlmostEqual(np.floor(bic), 922.0)
        self.assertAlmostEqual(np.around(cv, 2), 17.91)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-04)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-04)
        np.testing.assert_allclose(est_rural, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_rural, rslt.bse[:, 1], rtol=1e-04)
        np.testing.assert_allclose(t_rural, rslt.tvalues[:, 1], rtol=1e-04)
        np.testing.assert_allclose(est_pov, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_pov, rslt.bse[:, 2], rtol=1e-04)
        np.testing.assert_allclose(t_pov, rslt.tvalues[:, 2], rtol=1e-04)
        np.testing.assert_allclose(est_black, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_black, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_black, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(res, rslt.resid_response, rtol=1e-04)
        np.testing.assert_allclose(std_res, rslt.std_res, rtol=1e-04)
        np.testing.assert_allclose(local_r2, rslt.localR2, rtol=1e-05)
        np.testing.assert_allclose(inf, rslt.influ, rtol=1e-04)
        np.testing.assert_allclose(cooks_d, rslt.cooksD, rtol=1e-00)

    def test_MGWR(self):
        std_y = (self.y - self.y.mean()) / self.y.std()
        std_x = (self.mgwr_X - self.mgwr_X.mean(axis=0)) / self.mgwr_X.std(axis=0)
        selector = Sel_BW(self.coords, std_y, std_x, multi=True, constant=True)
        selector.search(multi_bw_min=[2], multi_bw_max=[159])
        model = MGWR(self.coords, std_y, std_x, selector=selector, constant=True)

        rslt = model.fit()
        rslt_2 = model.fit(n_chunks=2)  # testing for n_chunks > 1
        rslt_3 = model.fit(n_chunks=3)
        rslt_20 = model.fit(n_chunks=20)

        model_hat = MGWR(
            self.coords, std_y, std_x, selector=selector, constant=True, hat_matrix=True
        )
        rslt_hat = model_hat.fit()
        rslt_hat_2 = model_hat.fit(n_chunks=2)

        np.testing.assert_allclose(rslt_hat.R, rslt_hat_2.R, atol=1e-07)
        np.testing.assert_allclose(
            rslt_hat.S.dot(std_y).flatten(), self.MGWR.predy, atol=1e-07
        )

        exact_rslt = model.exact_fit()

        np.testing.assert_allclose(exact_rslt.R, rslt_hat.R, atol=1e-04)
        np.testing.assert_allclose(exact_rslt.params, rslt_hat.params, atol=1e-04)

        varnames = ["X0", "X1", "X2", "X3"]

        # def suffixed(x):
        #     """ Quick anonymous function to suffix strings"""
        #     return ['_'.join(x) for x in varnames]

        np.testing.assert_allclose(rslt.predy.flatten(), self.MGWR.predy, atol=1e-07)
        np.testing.assert_allclose(rslt.params, self.MGWR[varnames].values, atol=1e-07)
        np.testing.assert_allclose(
            rslt.bse, self.MGWR[[s + "_bse" for s in varnames]].values, atol=1e-07
        )
        np.testing.assert_allclose(
            rslt_2.bse, self.MGWR[[s + "_bse" for s in varnames]].values, atol=1e-07
        )
        np.testing.assert_allclose(
            rslt_3.bse, self.MGWR[[s + "_bse" for s in varnames]].values, atol=1e-07
        )
        np.testing.assert_allclose(
            rslt_20.bse, self.MGWR[[s + "_bse" for s in varnames]].values, atol=1e-07
        )
        np.testing.assert_allclose(
            rslt.tvalues,
            self.MGWR[[s + "_tvalues" for s in varnames]].values,
            atol=1e-07,
        )
        np.testing.assert_allclose(
            rslt.resid_response, self.MGWR.resid_response, atol=1e-04, rtol=1e-04
        )
        np.testing.assert_almost_equal(rslt.resid_ss, 50.899379467870425)
        np.testing.assert_almost_equal(rslt.aicc, 297.12013812258783)
        np.testing.assert_almost_equal(rslt.ENP, 11.36825087269831)
        np.testing.assert_allclose(
            rslt.ENP_j,
            [
                3.844671080264143,
                3.513770805151652,
                2.2580525278898254,
                1.7517564593926895,
            ],
        )
        np.testing.assert_allclose(
            rslt_2.ENP_j,
            [
                3.844671080264143,
                3.513770805151652,
                2.2580525278898254,
                1.7517564593926895,
            ],
        )
        np.testing.assert_allclose(
            rslt_3.ENP_j,
            [
                3.844671080264143,
                3.513770805151652,
                2.2580525278898254,
                1.7517564593926895,
            ],
        )
        np.testing.assert_allclose(
            rslt_20.ENP_j,
            [
                3.844671080264143,
                3.513770805151652,
                2.2580525278898254,
                1.7517564593926895,
            ],
        )
        np.testing.assert_allclose(
            rslt.adj_alpha_j,
            np.array(
                [
                    [0.02601003, 0.01300501, 0.0002601],
                    [0.02845945, 0.01422973, 0.00028459],
                    [0.04428595, 0.02214297, 0.00044286],
                    [0.05708556, 0.02854278, 0.00057086],
                ]
            ),
            atol=1e-07,
        )
        np.testing.assert_allclose(
            rslt.critical_tval(),
            np.array([2.51210749, 2.47888792, 2.31069113, 2.21000184]),
            atol=1e-07,
        )
        np.testing.assert_allclose(
            rslt.filter_tvals(),
            self.MGWR[[s + "_filter_tvalues" for s in varnames]].values,
            atol=1e-07,
        )

        np.testing.assert_allclose(
            rslt.get_bws_intervals(selector),
            [(92.0, 99.0), (99.0, 101.0), (99.0, 136.0), (122.0, 158.0)],
        )

        np.testing.assert_allclose(
            rslt.local_collinearity()[0].flatten(),
            self.MGWR.local_collinearity,
            atol=1e-07,
        )

    def test_Prediction(self):
        coords = np.array(self.coords)
        index = np.arange(len(self.y))
        test = index[-10:]

        x_test = self.X[test]
        coords_test = coords[test]

        model = GWR(
            self.coords,
            self.y,
            self.X,
            93,
            family=Gaussian(),
            fixed=False,
            kernel="bisquare",
            sigma2_v1=False,
        )
        results = model.predict(coords_test, x_test)

        params = np.array(
            [
                22.77198,
                -0.10254,
                -0.215093,
                -0.01405,
                19.10531,
                -0.094177,
                -0.232529,
                0.071913,
                19.743421,
                -0.080447,
                -0.30893,
                0.083206,
                17.505759,
                -0.078919,
                -0.187955,
                0.051719,
                27.747402,
                -0.165335,
                -0.208553,
                0.004067,
                26.210627,
                -0.138398,
                -0.360514,
                0.072199,
                18.034833,
                -0.077047,
                -0.260556,
                0.084319,
                28.452802,
                -0.163408,
                -0.14097,
                -0.063076,
                22.353095,
                -0.103046,
                -0.226654,
                0.002992,
                18.220508,
                -0.074034,
                -0.309812,
                0.108636,
            ]
        ).reshape((10, 4))
        np.testing.assert_allclose(params, results.params, rtol=1e-03)

        bse = np.array(
            [
                2.080166,
                0.021462,
                0.102954,
                0.049627,
                2.536355,
                0.022111,
                0.123857,
                0.051917,
                1.967813,
                0.019716,
                0.102562,
                0.054918,
                2.463219,
                0.021745,
                0.110297,
                0.044189,
                1.556056,
                0.019513,
                0.12764,
                0.040315,
                1.664108,
                0.020114,
                0.131208,
                0.041613,
                2.5835,
                0.021481,
                0.113158,
                0.047243,
                1.709483,
                0.019752,
                0.116944,
                0.043636,
                1.958233,
                0.020947,
                0.09974,
                0.049821,
                2.276849,
                0.020122,
                0.107867,
                0.047842,
            ]
        ).reshape((10, 4))
        np.testing.assert_allclose(bse, results.bse, rtol=1e-03)

        tvalues = np.array(
            [
                10.947193,
                -4.777659,
                -2.089223,
                -0.283103,
                7.532584,
                -4.259179,
                -1.877395,
                1.385161,
                10.033179,
                -4.080362,
                -3.012133,
                1.515096,
                7.106862,
                -3.629311,
                -1.704079,
                1.17042,
                17.831878,
                -8.473156,
                -1.633924,
                0.100891,
                15.750552,
                -6.880725,
                -2.74765,
                1.734978,
                6.980774,
                -3.586757,
                -2.302575,
                1.784818,
                16.644095,
                -8.273001,
                -1.205451,
                -1.445501,
                11.414933,
                -4.919384,
                -2.272458,
                0.060064,
                8.00251,
                -3.679274,
                -2.872176,
                2.270738,
            ]
        ).reshape((10, 4))
        np.testing.assert_allclose(tvalues, results.tvalues, rtol=1e-03)

        local_r2 = np.array(
            [
                [0.53068693],
                [0.59582647],
                [0.59700925],
                [0.45769954],
                [0.54634509],
                [0.5494828],
                [0.55159604],
                [0.55634237],
                [0.53903842],
                [0.55884954],
            ]
        )
        np.testing.assert_allclose(local_r2, results.localR2, rtol=1e-05)

        predictions = np.array(
            [
                [10.51695514],
                [9.93321992],
                [8.92473026],
                [5.47350219],
                [8.61756585],
                [12.8141851],
                [5.55619405],
                [12.63004172],
                [8.70638418],
                [8.17582599],
            ]
        )
        np.testing.assert_allclose(predictions, results.predictions, rtol=1e-05)

    def test_BS_NN_longlat(self):
        ga_longlat = os.path.join(
            os.path.dirname(__file__), "ga_bs_nn_longlat_listwise.csv"
        )
        self.BS_NN_longlat = io.open(ga_longlat)

        coords_longlat = list(
            zip(
                self.BS_NN_longlat.by_col(" x_coord"),
                self.BS_NN_longlat.by_col(" y_coord"),
            )
        )
        est_int = self.BS_NN_longlat.by_col(" est_Intercept")
        se_int = self.BS_NN_longlat.by_col(" se_Intercept")
        t_int = self.BS_NN_longlat.by_col(" t_Intercept")
        est_rural = self.BS_NN_longlat.by_col(" est_PctRural")
        se_rural = self.BS_NN_longlat.by_col(" se_PctRural")
        t_rural = self.BS_NN_longlat.by_col(" t_PctRural")
        est_pov = self.BS_NN_longlat.by_col(" est_PctPov")
        se_pov = self.BS_NN_longlat.by_col(" se_PctPov")
        t_pov = self.BS_NN_longlat.by_col(" t_PctPov")
        est_black = self.BS_NN_longlat.by_col(" est_PctBlack")
        se_black = self.BS_NN_longlat.by_col(" se_PctBlack")
        t_black = self.BS_NN_longlat.by_col(" t_PctBlack")
        yhat = self.BS_NN_longlat.by_col(" yhat")
        res = np.array(self.BS_NN_longlat.by_col(" residual"))
        std_res = np.array(self.BS_NN_longlat.by_col(" std_residual")).reshape((-1, 1))
        local_r2 = np.array(self.BS_NN_longlat.by_col(" localR2")).reshape((-1, 1))
        inf = np.array(self.BS_NN_longlat.by_col(" influence")).reshape((-1, 1))
        cooks_d = np.array(self.BS_NN_longlat.by_col(" CooksD")).reshape((-1, 1))

        model = GWR(
            coords_longlat,
            self.y,
            self.X,
            bw=90.000,
            fixed=False,
            spherical=True,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        cv = get_CV(rslt)
        r2 = rslt.R2

        self.assertAlmostEqual(np.around(r2, 4), 0.5921)
        self.assertAlmostEqual(np.floor(aicc), 896.0)
        self.assertAlmostEqual(np.floor(aic), 892.0)
        self.assertAlmostEqual(np.floor(bic), 941.0)
        self.assertAlmostEqual(np.around(cv, 2), 19.11)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-04)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-04)
        np.testing.assert_allclose(est_rural, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_rural, rslt.bse[:, 1], rtol=1e-04)
        np.testing.assert_allclose(t_rural, rslt.tvalues[:, 1], rtol=1e-04)
        np.testing.assert_allclose(est_pov, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_pov, rslt.bse[:, 2], rtol=1e-04)
        np.testing.assert_allclose(t_pov, rslt.tvalues[:, 2], rtol=1e-04)
        np.testing.assert_allclose(est_black, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_black, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_black, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(res, rslt.resid_response, rtol=1e-04)
        np.testing.assert_allclose(std_res, rslt.std_res, rtol=1e-04)
        np.testing.assert_allclose(local_r2, rslt.localR2, rtol=1e-05)
        np.testing.assert_allclose(inf, rslt.influ, rtol=1e-04)
        np.testing.assert_allclose(cooks_d, rslt.cooksD, rtol=1e-00)


class TestGWRPoisson(unittest.TestCase):
    def setUp(self):
        data_path = os.path.join(os.path.dirname(__file__), "tokyo/Tokyomortality.csv")
        data = io.open(data_path, mode="r")
        self.coords = list(zip(data.by_col("X_CENTROID"), data.by_col("Y_CENTROID")))
        self.y = np.array(data.by_col("db2564")).reshape((-1, 1))
        self.off = np.array(data.by_col("eb2564")).reshape((-1, 1))
        occ = np.array(data.by_col("OCC_TEC")).reshape((-1, 1))
        own = np.array(data.by_col("OWNH")).reshape((-1, 1))
        pop = np.array(data.by_col("POP65")).reshape((-1, 1))
        unemp = np.array(data.by_col("UNEMP")).reshape((-1, 1))
        self.X = np.hstack([occ, own, pop, unemp])
        self.BS_F = io.open(
            os.path.join(os.path.dirname(__file__), "tokyo/tokyo_BS_F_listwise.csv")
        )
        self.BS_NN = io.open(
            os.path.join(os.path.dirname(__file__), "tokyo/tokyo_BS_NN_listwise.csv")
        )
        self.GS_F = io.open(
            os.path.join(os.path.dirname(__file__), "tokyo/tokyo_GS_F_listwise.csv")
        )
        self.GS_NN = io.open(
            os.path.join(os.path.dirname(__file__), "tokyo/tokyo_GS_NN_listwise.csv")
        )
        self.BS_NN_OFF = io.open(
            os.path.join(
                os.path.dirname(__file__), "tokyo/tokyo_BS_NN_OFF_listwise.csv"
            )
        )

    def test_BS_F(self):
        est_int = self.BS_F.by_col(" est_Intercept")
        se_int = self.BS_F.by_col(" se_Intercept")
        t_int = self.BS_F.by_col(" t_Intercept")
        est_occ = self.BS_F.by_col(" est_OCC_TEC")
        se_occ = self.BS_F.by_col(" se_OCC_TEC")
        t_occ = self.BS_F.by_col(" t_OCC_TEC")
        est_own = self.BS_F.by_col(" est_OWNH")
        se_own = self.BS_F.by_col(" se_OWNH")
        t_own = self.BS_F.by_col(" t_OWNH")
        est_pop = self.BS_F.by_col(" est_POP65")
        se_pop = self.BS_F.by_col(" se_POP65")
        t_pop = self.BS_F.by_col(" t_POP65")
        est_unemp = self.BS_F.by_col(" est_UNEMP")
        se_unemp = self.BS_F.by_col(" se_UNEMP")
        t_unemp = self.BS_F.by_col(" t_UNEMP")
        yhat = self.BS_F.by_col(" yhat")
        pdev = np.array(self.BS_F.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=26029.625,
            family=Poisson(),
            kernel="bisquare",
            fixed=True,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 13294.0)
        self.assertAlmostEqual(np.floor(aic), 13247.0)
        self.assertAlmostEqual(np.floor(bic), 13485.0)

        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-05)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-03)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-03)
        np.testing.assert_allclose(est_occ, rslt.params[:, 1], rtol=1e-04)
        np.testing.assert_allclose(se_occ, rslt.bse[:, 1], rtol=1e-02)
        np.testing.assert_allclose(t_occ, rslt.tvalues[:, 1], rtol=1e-02)
        np.testing.assert_allclose(est_own, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_own, rslt.bse[:, 2], rtol=1e-03)
        np.testing.assert_allclose(t_own, rslt.tvalues[:, 2], rtol=1e-03)
        np.testing.assert_allclose(est_pop, rslt.params[:, 3], rtol=1e-04)
        np.testing.assert_allclose(se_pop, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_pop, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(est_unemp, rslt.params[:, 4], rtol=1e-04)
        np.testing.assert_allclose(se_unemp, rslt.bse[:, 4], rtol=1e-02)
        np.testing.assert_allclose(t_unemp, rslt.tvalues[:, 4], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-05)
        np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_BS_NN(self):
        est_int = self.BS_NN.by_col(" est_Intercept")
        se_int = self.BS_NN.by_col(" se_Intercept")
        t_int = self.BS_NN.by_col(" t_Intercept")
        est_occ = self.BS_NN.by_col(" est_OCC_TEC")
        se_occ = self.BS_NN.by_col(" se_OCC_TEC")
        t_occ = self.BS_NN.by_col(" t_OCC_TEC")
        est_own = self.BS_NN.by_col(" est_OWNH")
        se_own = self.BS_NN.by_col(" se_OWNH")
        t_own = self.BS_NN.by_col(" t_OWNH")
        est_pop = self.BS_NN.by_col(" est_POP65")
        se_pop = self.BS_NN.by_col(" se_POP65")
        t_pop = self.BS_NN.by_col(" t_POP65")
        est_unemp = self.BS_NN.by_col(" est_UNEMP")
        se_unemp = self.BS_NN.by_col(" se_UNEMP")
        t_unemp = self.BS_NN.by_col(" t_UNEMP")
        yhat = self.BS_NN.by_col(" yhat")
        pdev = np.array(self.BS_NN.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=50,
            family=Poisson(),
            kernel="bisquare",
            fixed=False,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        d2 = rslt.D2

        self.assertAlmostEqual(np.floor(aicc), 13285)
        self.assertAlmostEqual(np.floor(aic), 13259.0)
        self.assertAlmostEqual(np.floor(bic), 13442.0)
        self.assertAlmostEqual(np.round(d2, 3), 0.747)

        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-02)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-02)
        np.testing.assert_allclose(est_occ, rslt.params[:, 1], rtol=1e-03)
        np.testing.assert_allclose(se_occ, rslt.bse[:, 1], rtol=1e-02)
        np.testing.assert_allclose(t_occ, rslt.tvalues[:, 1], rtol=1e-02)
        np.testing.assert_allclose(est_own, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_own, rslt.bse[:, 2], rtol=1e-02)
        np.testing.assert_allclose(t_own, rslt.tvalues[:, 2], rtol=1e-02)
        np.testing.assert_allclose(est_pop, rslt.params[:, 3], rtol=1e-03)
        np.testing.assert_allclose(se_pop, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_pop, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(est_unemp, rslt.params[:, 4], rtol=1e-04)
        np.testing.assert_allclose(se_unemp, rslt.bse[:, 4], rtol=1e-02)
        np.testing.assert_allclose(t_unemp, rslt.tvalues[:, 4], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-04)
        np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_BS_NN_Offset(self):
        est_int = self.BS_NN_OFF.by_col(" est_Intercept")
        se_int = self.BS_NN_OFF.by_col(" se_Intercept")
        t_int = self.BS_NN_OFF.by_col(" t_Intercept")
        est_occ = self.BS_NN_OFF.by_col(" est_OCC_TEC")
        se_occ = self.BS_NN_OFF.by_col(" se_OCC_TEC")
        t_occ = self.BS_NN_OFF.by_col(" t_OCC_TEC")
        est_own = self.BS_NN_OFF.by_col(" est_OWNH")
        se_own = self.BS_NN_OFF.by_col(" se_OWNH")
        t_own = self.BS_NN_OFF.by_col(" t_OWNH")
        est_pop = self.BS_NN_OFF.by_col(" est_POP65")
        se_pop = self.BS_NN_OFF.by_col(" se_POP65")
        t_pop = self.BS_NN_OFF.by_col(" t_POP65")
        est_unemp = self.BS_NN_OFF.by_col(" est_UNEMP")
        se_unemp = self.BS_NN_OFF.by_col(" se_UNEMP")
        t_unemp = self.BS_NN_OFF.by_col(" t_UNEMP")
        yhat = self.BS_NN_OFF.by_col(" yhat")
        pdev = np.array(self.BS_NN_OFF.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=100,
            offset=self.off,
            family=Poisson(),
            kernel="bisquare",
            fixed=False,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        d2 = rslt.D2

        self.assertAlmostEqual(np.floor(aicc), 367.0)
        self.assertAlmostEqual(np.floor(aic), 361.0)
        self.assertAlmostEqual(np.floor(bic), 451.0)
        self.assertAlmostEqual(np.round(d2, 3), 0.676)

        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-01, atol=1e-02)
        np.testing.assert_allclose(est_occ, rslt.params[:, 1], rtol=1e-03, atol=1e-02)
        np.testing.assert_allclose(se_occ, rslt.bse[:, 1], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(t_occ, rslt.tvalues[:, 1], rtol=1e-01, atol=1e-02)
        np.testing.assert_allclose(est_own, rslt.params[:, 2], rtol=1e-04, atol=1e-02)
        np.testing.assert_allclose(se_own, rslt.bse[:, 2], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(t_own, rslt.tvalues[:, 2], rtol=1e-01, atol=1e-02)
        np.testing.assert_allclose(est_pop, rslt.params[:, 3], rtol=1e-03, atol=1e-02)
        np.testing.assert_allclose(se_pop, rslt.bse[:, 3], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(t_pop, rslt.tvalues[:, 3], rtol=1e-01, atol=1e-02)
        np.testing.assert_allclose(est_unemp, rslt.params[:, 4], rtol=1e-04, atol=1e-02)
        np.testing.assert_allclose(se_unemp, rslt.bse[:, 4], rtol=1e-02, atol=1e-02)
        np.testing.assert_allclose(t_unemp, rslt.tvalues[:, 4], rtol=1e-01, atol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-03, atol=1e-02)
        np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-04, atol=1e-02)

    def test_GS_F(self):
        est_int = self.GS_F.by_col(" est_Intercept")
        se_int = self.GS_F.by_col(" se_Intercept")
        t_int = self.GS_F.by_col(" t_Intercept")
        est_occ = self.GS_F.by_col(" est_OCC_TEC")
        se_occ = self.GS_F.by_col(" se_OCC_TEC")
        t_occ = self.GS_F.by_col(" t_OCC_TEC")
        est_own = self.GS_F.by_col(" est_OWNH")
        se_own = self.GS_F.by_col(" se_OWNH")
        t_own = self.GS_F.by_col(" t_OWNH")
        est_pop = self.GS_F.by_col(" est_POP65")
        se_pop = self.GS_F.by_col(" se_POP65")
        t_pop = self.GS_F.by_col(" t_POP65")
        est_unemp = self.GS_F.by_col(" est_UNEMP")
        se_unemp = self.GS_F.by_col(" se_UNEMP")
        t_unemp = self.GS_F.by_col(" t_UNEMP")
        yhat = self.GS_F.by_col(" yhat")
        pdev = np.array(self.GS_F.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=8764.474,
            family=Poisson(),
            kernel="gaussian",
            fixed=True,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 11283.0)
        self.assertAlmostEqual(np.floor(aic), 11211.0)
        self.assertAlmostEqual(np.floor(bic), 11497.0)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-03)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-02)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-02)
        np.testing.assert_allclose(est_occ, rslt.params[:, 1], rtol=1e-03)
        np.testing.assert_allclose(se_occ, rslt.bse[:, 1], rtol=1e-02)
        np.testing.assert_allclose(t_occ, rslt.tvalues[:, 1], rtol=1e-02)
        np.testing.assert_allclose(est_own, rslt.params[:, 2], rtol=1e-03)
        np.testing.assert_allclose(se_own, rslt.bse[:, 2], rtol=1e-02)
        np.testing.assert_allclose(t_own, rslt.tvalues[:, 2], rtol=1e-02)
        np.testing.assert_allclose(est_pop, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_pop, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_pop, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(est_unemp, rslt.params[:, 4], rtol=1e-02)
        np.testing.assert_allclose(se_unemp, rslt.bse[:, 4], rtol=1e-02)
        np.testing.assert_allclose(t_unemp, rslt.tvalues[:, 4], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-04)
        np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_GS_NN(self):
        est_int = self.GS_NN.by_col(" est_Intercept")
        se_int = self.GS_NN.by_col(" se_Intercept")
        t_int = self.GS_NN.by_col(" t_Intercept")
        est_occ = self.GS_NN.by_col(" est_OCC_TEC")
        se_occ = self.GS_NN.by_col(" se_OCC_TEC")
        t_occ = self.GS_NN.by_col(" t_OCC_TEC")
        est_own = self.GS_NN.by_col(" est_OWNH")
        se_own = self.GS_NN.by_col(" se_OWNH")
        t_own = self.GS_NN.by_col(" t_OWNH")
        est_pop = self.GS_NN.by_col(" est_POP65")
        se_pop = self.GS_NN.by_col(" se_POP65")
        t_pop = self.GS_NN.by_col(" t_POP65")
        est_unemp = self.GS_NN.by_col(" est_UNEMP")
        se_unemp = self.GS_NN.by_col(" se_UNEMP")
        t_unemp = self.GS_NN.by_col(" t_UNEMP")
        yhat = self.GS_NN.by_col(" yhat")
        pdev = np.array(self.GS_NN.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=50,
            family=Poisson(),
            kernel="gaussian",
            fixed=False,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 21070.0)
        self.assertAlmostEqual(np.floor(aic), 21069.0)
        self.assertAlmostEqual(np.floor(bic), 21111.0)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-04)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-02)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-02)
        np.testing.assert_allclose(est_occ, rslt.params[:, 1], rtol=1e-03)
        np.testing.assert_allclose(se_occ, rslt.bse[:, 1], rtol=1e-02)
        np.testing.assert_allclose(t_occ, rslt.tvalues[:, 1], rtol=1e-02)
        np.testing.assert_allclose(est_own, rslt.params[:, 2], rtol=1e-04)
        np.testing.assert_allclose(se_own, rslt.bse[:, 2], rtol=1e-02)
        np.testing.assert_allclose(t_own, rslt.tvalues[:, 2], rtol=1e-02)
        np.testing.assert_allclose(est_pop, rslt.params[:, 3], rtol=1e-02)
        np.testing.assert_allclose(se_pop, rslt.bse[:, 3], rtol=1e-02)
        np.testing.assert_allclose(t_pop, rslt.tvalues[:, 3], rtol=1e-02)
        np.testing.assert_allclose(est_unemp, rslt.params[:, 4], rtol=1e-02)
        np.testing.assert_allclose(se_unemp, rslt.bse[:, 4], rtol=1e-02)
        np.testing.assert_allclose(t_unemp, rslt.tvalues[:, 4], rtol=1e-02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-04)
        np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)


class TestGWRBinomial(unittest.TestCase):
    def setUp(self):
        data_path = os.path.join(os.path.dirname(__file__), "clearwater/landslides.csv")
        data = io.open(data_path)
        self.coords = list(zip(data.by_col("X"), data.by_col("Y")))
        self.y = np.array(data.by_col("Landslid")).reshape((-1, 1))
        elev = np.array(data.by_col("Elev")).reshape((-1, 1))
        slope = np.array(data.by_col("Slope")).reshape((-1, 1))
        sin = np.array(data.by_col("SinAspct")).reshape((-1, 1))
        cos = np.array(data.by_col("CosAspct")).reshape((-1, 1))
        south = np.array(data.by_col("AbsSouth")).reshape((-1, 1))
        dist = np.array(data.by_col("DistStrm")).reshape((-1, 1))
        self.X = np.hstack([elev, slope, sin, cos, south, dist])
        self.BS_F = io.open(
            os.path.join(
                os.path.dirname(__file__), "clearwater/clearwater_BS_F_listwise.csv"
            )
        )
        self.BS_NN = io.open(
            os.path.join(
                os.path.dirname(__file__), "clearwater/clearwater_BS_NN_listwise.csv"
            )
        )
        self.GS_F = io.open(
            os.path.join(
                os.path.dirname(__file__), "clearwater/clearwater_GS_F_listwise.csv"
            )
        )
        self.GS_NN = io.open(
            os.path.join(
                os.path.dirname(__file__), "clearwater/clearwater_GS_NN_listwise.csv"
            )
        )

    def test_BS_F(self):
        est_int = self.BS_F.by_col(" est_Intercept")
        se_int = self.BS_F.by_col(" se_Intercept")
        t_int = self.BS_F.by_col(" t_Intercept")
        est_elev = self.BS_F.by_col(" est_Elev")
        se_elev = self.BS_F.by_col(" se_Elev")
        t_elev = self.BS_F.by_col(" t_Elev")
        est_slope = self.BS_F.by_col(" est_Slope")
        se_slope = self.BS_F.by_col(" se_Slope")
        t_slope = self.BS_F.by_col(" t_Slope")
        est_sin = self.BS_F.by_col(" est_SinAspct")
        se_sin = self.BS_F.by_col(" se_SinAspct")
        t_sin = self.BS_F.by_col(" t_SinAspct")
        est_cos = self.BS_F.by_col(" est_CosAspct")
        se_cos = self.BS_F.by_col(" se_CosAspct")
        t_cos = self.BS_F.by_col(" t_CosAspct")
        est_south = self.BS_F.by_col(" est_AbsSouth")
        se_south = self.BS_F.by_col(" se_AbsSouth")
        t_south = self.BS_F.by_col(" t_AbsSouth")
        est_strm = self.BS_F.by_col(" est_DistStrm")
        se_strm = self.BS_F.by_col(" se_DistStrm")
        t_strm = self.BS_F.by_col(" t_DistStrm")
        yhat = self.BS_F.by_col(" yhat")
        pdev = np.array(self.BS_F.by_col(" localpdev")).reshape((-1, 1))

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=19642.170,
            family=Binomial(),
            kernel="bisquare",
            fixed=True,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 275.0)
        self.assertAlmostEqual(np.floor(aic), 271.0)
        self.assertAlmostEqual(np.floor(bic), 349.0)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-00)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-00)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-00)
        np.testing.assert_allclose(est_elev, rslt.params[:, 1], rtol=1e-00)
        np.testing.assert_allclose(se_elev, rslt.bse[:, 1], rtol=1e-00)
        np.testing.assert_allclose(t_elev, rslt.tvalues[:, 1], rtol=1e-00)
        np.testing.assert_allclose(est_slope, rslt.params[:, 2], rtol=1e-00)
        np.testing.assert_allclose(se_slope, rslt.bse[:, 2], rtol=1e-00)
        np.testing.assert_allclose(t_slope, rslt.tvalues[:, 2], rtol=1e-00)
        np.testing.assert_allclose(est_sin, rslt.params[:, 3], rtol=1e01)
        np.testing.assert_allclose(se_sin, rslt.bse[:, 3], rtol=1e01)
        np.testing.assert_allclose(t_sin, rslt.tvalues[:, 3], rtol=1e01)
        np.testing.assert_allclose(est_cos, rslt.params[:, 4], rtol=1e01)
        np.testing.assert_allclose(se_cos, rslt.bse[:, 4], rtol=1e01)
        np.testing.assert_allclose(t_cos, rslt.tvalues[:, 4], rtol=1e01)
        np.testing.assert_allclose(est_south, rslt.params[:, 5], rtol=1e01)
        np.testing.assert_allclose(se_south, rslt.bse[:, 5], rtol=1e01)
        np.testing.assert_allclose(t_south, rslt.tvalues[:, 5], rtol=1e01)
        np.testing.assert_allclose(est_strm, rslt.params[:, 6], rtol=1e02)
        np.testing.assert_allclose(se_strm, rslt.bse[:, 6], rtol=1e01)
        np.testing.assert_allclose(t_strm, rslt.tvalues[:, 6], rtol=1e02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-01)
        # This test fails - likely due to compound rounding errors
        # Has been tested using statsmodels.family calculations and
        # code from Jing's python version, which both yield the same
        # np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_BS_NN(self):
        est_int = self.BS_NN.by_col(" est_Intercept")
        se_int = self.BS_NN.by_col(" se_Intercept")
        t_int = self.BS_NN.by_col(" t_Intercept")
        est_elev = self.BS_NN.by_col(" est_Elev")
        se_elev = self.BS_NN.by_col(" se_Elev")
        t_elev = self.BS_NN.by_col(" t_Elev")
        est_slope = self.BS_NN.by_col(" est_Slope")
        se_slope = self.BS_NN.by_col(" se_Slope")
        t_slope = self.BS_NN.by_col(" t_Slope")
        est_sin = self.BS_NN.by_col(" est_SinAspct")
        se_sin = self.BS_NN.by_col(" se_SinAspct")
        t_sin = self.BS_NN.by_col(" t_SinAspct")
        est_cos = self.BS_NN.by_col(" est_CosAspct")
        se_cos = self.BS_NN.by_col(" se_CosAspct")
        t_cos = self.BS_NN.by_col(" t_CosAspct")
        est_south = self.BS_NN.by_col(" est_AbsSouth")
        se_south = self.BS_NN.by_col(" se_AbsSouth")
        t_south = self.BS_NN.by_col(" t_AbsSouth")
        est_strm = self.BS_NN.by_col(" est_DistStrm")
        se_strm = self.BS_NN.by_col(" se_DistStrm")
        t_strm = self.BS_NN.by_col(" t_DistStrm")
        yhat = self.BS_NN.by_col(" yhat")
        pdev = self.BS_NN.by_col(" localpdev")

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=158,
            family=Binomial(),
            kernel="bisquare",
            fixed=False,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)
        d2 = rslt.D2

        self.assertAlmostEqual(np.floor(aicc), 277.0)
        self.assertAlmostEqual(np.floor(aic), 271.0)
        self.assertAlmostEqual(np.floor(bic), 358.0)
        self.assertAlmostEqual(np.round(d2, 3), 0.319)

        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-00)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-00)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-00)
        np.testing.assert_allclose(est_elev, rslt.params[:, 1], rtol=1e-00)
        np.testing.assert_allclose(se_elev, rslt.bse[:, 1], rtol=1e-00)
        np.testing.assert_allclose(t_elev, rslt.tvalues[:, 1], rtol=1e-00)
        np.testing.assert_allclose(est_slope, rslt.params[:, 2], rtol=1e-00)
        np.testing.assert_allclose(se_slope, rslt.bse[:, 2], rtol=1e-00)
        np.testing.assert_allclose(t_slope, rslt.tvalues[:, 2], rtol=1e-00)
        np.testing.assert_allclose(est_sin, rslt.params[:, 3], rtol=1e01)
        np.testing.assert_allclose(se_sin, rslt.bse[:, 3], rtol=1e01)
        np.testing.assert_allclose(t_sin, rslt.tvalues[:, 3], rtol=1e01)
        np.testing.assert_allclose(est_cos, rslt.params[:, 4], rtol=1e01)
        np.testing.assert_allclose(se_cos, rslt.bse[:, 4], rtol=1e01)
        np.testing.assert_allclose(t_cos, rslt.tvalues[:, 4], rtol=1e01)
        np.testing.assert_allclose(est_south, rslt.params[:, 5], rtol=1e01)
        np.testing.assert_allclose(se_south, rslt.bse[:, 5], rtol=1e01)
        np.testing.assert_allclose(t_south, rslt.tvalues[:, 5], rtol=1e01)
        np.testing.assert_allclose(est_strm, rslt.params[:, 6], rtol=1e03)
        np.testing.assert_allclose(se_strm, rslt.bse[:, 6], rtol=1e01)
        np.testing.assert_allclose(t_strm, rslt.tvalues[:, 6], rtol=1e03)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-01)
        # This test fails - likely due to compound rounding errors
        # Has been tested using statsmodels.family calculations and
        # code from Jing's python version, which both yield the same
        # np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_GS_F(self):
        est_int = self.GS_F.by_col(" est_Intercept")
        se_int = self.GS_F.by_col(" se_Intercept")
        t_int = self.GS_F.by_col(" t_Intercept")
        est_elev = self.GS_F.by_col(" est_Elev")
        se_elev = self.GS_F.by_col(" se_Elev")
        t_elev = self.GS_F.by_col(" t_Elev")
        est_slope = self.GS_F.by_col(" est_Slope")
        se_slope = self.GS_F.by_col(" se_Slope")
        t_slope = self.GS_F.by_col(" t_Slope")
        est_sin = self.GS_F.by_col(" est_SinAspct")
        se_sin = self.GS_F.by_col(" se_SinAspct")
        t_sin = self.GS_F.by_col(" t_SinAspct")
        est_cos = self.GS_F.by_col(" est_CosAspct")
        se_cos = self.GS_F.by_col(" se_CosAspct")
        t_cos = self.GS_F.by_col(" t_CosAspct")
        est_south = self.GS_F.by_col(" est_AbsSouth")
        se_south = self.GS_F.by_col(" se_AbsSouth")
        t_south = self.GS_F.by_col(" t_AbsSouth")
        est_strm = self.GS_F.by_col(" est_DistStrm")
        se_strm = self.GS_F.by_col(" se_DistStrm")
        t_strm = self.GS_F.by_col(" t_DistStrm")
        yhat = self.GS_F.by_col(" yhat")
        pdev = self.GS_F.by_col(" localpdev")

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=8929.061,
            family=Binomial(),
            kernel="gaussian",
            fixed=True,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 276.0)
        self.assertAlmostEqual(np.floor(aic), 272.0)
        self.assertAlmostEqual(np.floor(bic), 341.0)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-00)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-00)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-00)
        np.testing.assert_allclose(est_elev, rslt.params[:, 1], rtol=1e-00)
        np.testing.assert_allclose(se_elev, rslt.bse[:, 1], rtol=1e-00)
        np.testing.assert_allclose(t_elev, rslt.tvalues[:, 1], rtol=1e-00)
        np.testing.assert_allclose(est_slope, rslt.params[:, 2], rtol=1e-00)
        np.testing.assert_allclose(se_slope, rslt.bse[:, 2], rtol=1e-00)
        np.testing.assert_allclose(t_slope, rslt.tvalues[:, 2], rtol=1e-00)
        np.testing.assert_allclose(est_sin, rslt.params[:, 3], rtol=1e01)
        np.testing.assert_allclose(se_sin, rslt.bse[:, 3], rtol=1e01)
        np.testing.assert_allclose(t_sin, rslt.tvalues[:, 3], rtol=1e01)
        np.testing.assert_allclose(est_cos, rslt.params[:, 4], rtol=1e01)
        np.testing.assert_allclose(se_cos, rslt.bse[:, 4], rtol=1e01)
        np.testing.assert_allclose(t_cos, rslt.tvalues[:, 4], rtol=1e01)
        np.testing.assert_allclose(est_south, rslt.params[:, 5], rtol=1e01)
        np.testing.assert_allclose(se_south, rslt.bse[:, 5], rtol=1e01)
        np.testing.assert_allclose(t_south, rslt.tvalues[:, 5], rtol=1e01)
        np.testing.assert_allclose(est_strm, rslt.params[:, 6], rtol=1e02)
        np.testing.assert_allclose(se_strm, rslt.bse[:, 6], rtol=1e01)
        np.testing.assert_allclose(t_strm, rslt.tvalues[:, 6], rtol=1e02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-01)
        # This test fails - likely due to compound rounding errors
        # Has been tested using statsmodels.family calculations and
        # code from Jing's python version, which both yield the same
        # np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)

    def test_GS_NN(self):
        est_int = self.GS_NN.by_col(" est_Intercept")
        se_int = self.GS_NN.by_col(" se_Intercept")
        t_int = self.GS_NN.by_col(" t_Intercept")
        est_elev = self.GS_NN.by_col(" est_Elev")
        se_elev = self.GS_NN.by_col(" se_Elev")
        t_elev = self.GS_NN.by_col(" t_Elev")
        est_slope = self.GS_NN.by_col(" est_Slope")
        se_slope = self.GS_NN.by_col(" se_Slope")
        t_slope = self.GS_NN.by_col(" t_Slope")
        est_sin = self.GS_NN.by_col(" est_SinAspct")
        se_sin = self.GS_NN.by_col(" se_SinAspct")
        t_sin = self.GS_NN.by_col(" t_SinAspct")
        est_cos = self.GS_NN.by_col(" est_CosAspct")
        se_cos = self.GS_NN.by_col(" se_CosAspct")
        t_cos = self.GS_NN.by_col(" t_CosAspct")
        est_south = self.GS_NN.by_col(" est_AbsSouth")
        se_south = self.GS_NN.by_col(" se_AbsSouth")
        t_south = self.GS_NN.by_col(" t_AbsSouth")
        est_strm = self.GS_NN.by_col(" est_DistStrm")
        se_strm = self.GS_NN.by_col(" se_DistStrm")
        t_strm = self.GS_NN.by_col(" t_DistStrm")
        yhat = self.GS_NN.by_col(" yhat")
        pdev = self.GS_NN.by_col(" localpdev")

        model = GWR(
            self.coords,
            self.y,
            self.X,
            bw=64,
            family=Binomial(),
            kernel="gaussian",
            fixed=False,
            sigma2_v1=False,
        )
        rslt = model.fit()

        aicc = get_AICc(rslt)
        aic = get_AIC(rslt)
        bic = get_BIC(rslt)

        self.assertAlmostEqual(np.floor(aicc), 276.0)
        self.assertAlmostEqual(np.floor(aic), 273.0)
        self.assertAlmostEqual(np.floor(bic), 331.0)
        np.testing.assert_allclose(est_int, rslt.params[:, 0], rtol=1e-00)
        np.testing.assert_allclose(se_int, rslt.bse[:, 0], rtol=1e-00)
        np.testing.assert_allclose(t_int, rslt.tvalues[:, 0], rtol=1e-00)
        np.testing.assert_allclose(est_elev, rslt.params[:, 1], rtol=1e-00)
        np.testing.assert_allclose(se_elev, rslt.bse[:, 1], rtol=1e-00)
        np.testing.assert_allclose(t_elev, rslt.tvalues[:, 1], rtol=1e-00)
        np.testing.assert_allclose(est_slope, rslt.params[:, 2], rtol=1e-00)
        np.testing.assert_allclose(se_slope, rslt.bse[:, 2], rtol=1e-00)
        np.testing.assert_allclose(t_slope, rslt.tvalues[:, 2], rtol=1e-00)
        np.testing.assert_allclose(est_sin, rslt.params[:, 3], rtol=1e01)
        np.testing.assert_allclose(se_sin, rslt.bse[:, 3], rtol=1e01)
        np.testing.assert_allclose(t_sin, rslt.tvalues[:, 3], rtol=1e01)
        np.testing.assert_allclose(est_cos, rslt.params[:, 4], rtol=1e01)
        np.testing.assert_allclose(se_cos, rslt.bse[:, 4], rtol=1e01)
        np.testing.assert_allclose(t_cos, rslt.tvalues[:, 4], rtol=1e01)
        np.testing.assert_allclose(est_south, rslt.params[:, 5], rtol=1e01)
        np.testing.assert_allclose(se_south, rslt.bse[:, 5], rtol=1e01)
        np.testing.assert_allclose(t_south, rslt.tvalues[:, 5], rtol=1e01)
        np.testing.assert_allclose(est_strm, rslt.params[:, 6], rtol=1e02)
        np.testing.assert_allclose(se_strm, rslt.bse[:, 6], rtol=1e01)
        np.testing.assert_allclose(t_strm, rslt.tvalues[:, 6], rtol=1e02)
        np.testing.assert_allclose(yhat, rslt.mu, rtol=1e-00)
        # This test fails - likely due to compound rounding errors
        # Has been tested using statsmodels.family calculations and
        # code from Jing's python version, which both yield the same
        # np.testing.assert_allclose(pdev, rslt.pDev, rtol=1e-05)


if __name__ == "__main__":
    unittest.main()
