"""Couple the winning NNLS model to a bounded, learned hydrogen selectivity.

Both heads are trained without activation energy. Yield is computed as X*S/100
inside predict(), not repaired by truncating an independently predicted yield.
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from independent_nnls import base_estimator


class BoundedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, x, y, sample_weight=None):
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(x, y, sample_weight=sample_weight)
        return self

    def predict(self, x):
        return np.clip(self.estimator_.predict(x), 0., 100.)


def selectivity_members(seed):
    # Retain the two contributing model types from the former winning H2 blend.
    result = [('S100_reference', DummyRegressor(strategy='constant', constant=100.))]
    for name in ['GB-T', 'HGB_ServerConsensus']:
        model = base_estimator(name, seed)
        pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
            ('model', BoundedRegressor(model)),
        ])
        result.append((name, pipeline))
    return result


class SelectivityNNLS(BaseEstimator, RegressorMixin):
    """Choose blend weights using train-only 3-fold OOF yield reconstruction."""
    def __init__(self, random_state=42):
        self.random_state = random_state

    def fit(self, x, s, conversion, groups):
        members = selectivity_members(self.random_state)
        s, conversion, groups = np.asarray(s), np.asarray(conversion), np.asarray(groups)
        oof = np.empty((len(x), len(members)))
        splits = GroupKFold(3, shuffle=True, random_state=self.random_state)
        for train, valid in splits.split(x, s, groups):
            for j, (name, model) in enumerate(members):
                fitted = clone(model).fit(x.iloc[train], s[train])
                oof[valid, j] = fitted.predict(x.iloc[valid])
        # This loss is expressed in H2 yield percentage points, using OBSERVED
        # conversion of training pairs. No held-out conversion labels enter it.
        design = oof * conversion[:, None] / 100.
        response = s * conversion / 100.
        weights, _ = nnls(design, response)
        if weights.sum() <= 0:
            weights = np.eye(len(members))[np.argmin(np.mean((design-response[:, None])**2, axis=0))]
        self.weights_ = weights / weights.sum()
        self.inner_yield_rmse_ = float(np.sqrt(np.mean((design @ self.weights_-response)**2)))
        self.estimators_ = [(name, clone(model).fit(x, s)) for name, model in members]
        return self

    def predict(self, x):
        return np.column_stack([model.predict(x) for _, model in self.estimators_]) @ self.weights_


class StoichiometricNestedNNLSBlend:
    """Shared conversion head plus bounded selectivity, for CH4/inert feed.

    Public numerical output columns are conversion (%), yield (%), S_H2 (%).
    """
    def __init__(self, conversion_model, selectivity_model, conversion_features, selectivity_features):
        self.conversion_model = conversion_model
        self.selectivity_model = selectivity_model
        self.conversion_features = list(conversion_features)
        self.selectivity_features = list(selectivity_features)

    def predict(self, frame):
        conversion = self.conversion_model.predict(frame[self.conversion_features])
        selectivity = self.selectivity_model.predict(frame[self.selectivity_features])
        hydrogen = conversion * selectivity / 100.
        result = np.column_stack([conversion, hydrogen, selectivity])
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite physical-model output')
        if (conversion < -1e-9).any() or (conversion > 100+1e-9).any():
            raise ValueError('Conversion outside physical limits')
        if (selectivity < -1e-9).any() or (selectivity > 100+1e-9).any() or (hydrogen-conversion > 1e-9).any():
            raise ValueError('Stoichiometric constraint violated')
        return result


def conversion_members(seed):
    result = []
    for name in ['GB_ServerConsensus', 'XGBoost', 'LightGBM', 'HGB_ServerConsensus']:
        result.append((name, Pipeline([
            ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
            ('model', BoundedRegressor(base_estimator(name, seed))),
        ])))
    return result


def augmented_conversion_training(a, b, s_model, x_features, s_features):
    """Use single H2 labels as LATENT conversion supervision, not observations.

    With S estimated only from training pairs, X_latent = 100*Y/S. For Y>S,
    the feasible latent S is projected to Y (the X<=100 boundary). No predicted
    output is truncated. The latent-target provenance is exported separately.
    """
    unpaired = b.loc[~b['Experiment ID'].isin(set(a['Experiment ID']))].copy()
    s_hat = s_model.predict(unpaired[s_features])
    hydrogen = unpaired['Target value'].to_numpy(float)
    feasible_s = np.maximum(s_hat, hydrogen)
    latent_x = np.divide(100.*hydrogen, feasible_s, out=np.zeros_like(hydrogen), where=feasible_s>0)
    x = pd.concat([a[x_features], unpaired[x_features]], ignore_index=True)
    y = np.r_[a['Target value'].to_numpy(float), latent_x]
    return x, y, unpaired, s_hat, latent_x


class JointConversionNNLS:
    def __init__(self, estimators, weights):
        self.estimators_ = estimators
        self.weights_ = np.asarray(weights)

    def predict(self, x):
        return sum(weight*estimator.predict(x) for (_, estimator), weight in zip(self.estimators_, self.weights_) if weight>0.)


def fit_joint_model(a, b, s, x_features, s_features, seed):
    """Train-only inner OOF optimization with partial X/Y supervision.

    Both observed-label losses enter the simplex-constrained NNLS objective.
    Selectivity and the auxiliary X labels are reconstructed INSIDE each inner
    split, so a validation experiment cannot supply its own auxiliary target.
    """
    ids = np.array(sorted(set(a['Experiment ID']) | set(b['Experiment ID'])))
    from sklearn.model_selection import KFold
    xp = np.full((len(a), 4), np.nan)
    yp = np.full((len(b), 4), np.nan)
    for inner, (train_idx, valid_idx) in enumerate(KFold(3, shuffle=True, random_state=seed).split(ids)):
        valid_ids = set(ids[valid_idx])
        at = a.loc[~a['Experiment ID'].isin(valid_ids)]
        bt = b.loc[~b['Experiment ID'].isin(valid_ids)]
        st = s.loc[~s['Experiment ID'].isin(valid_ids)]
        av_mask = a['Experiment ID'].isin(valid_ids).to_numpy()
        bv_mask = b['Experiment ID'].isin(valid_ids).to_numpy()
        av, bv = a.loc[av_mask], b.loc[bv_mask]
        selectivity = SelectivityNNLS(seed+100+inner).fit(st[s_features], st['Observed selectivity (%)'], st['mean_x'], st['Experiment ID'])
        tx, ty, *_ = augmented_conversion_training(at, bt, selectivity, x_features, s_features)
        predicted_s = selectivity.predict(bv[s_features])
        for j, (_, member) in enumerate(conversion_members(seed+inner)):
            fitted = member.fit(tx, ty)
            xp[av_mask, j] = fitted.predict(av[x_features])
            yp[bv_mask, j] = fitted.predict(bv[x_features])*predicted_s/100.
    assert np.isfinite(xp).all() and np.isfinite(yp).all()
    # Equal importance for the two target MSEs, both in percentage points.
    design = np.vstack([xp/np.sqrt(len(a)), yp/np.sqrt(len(b))])
    response = np.r_[a['Target value'].to_numpy(float)/np.sqrt(len(a)), b['Target value'].to_numpy(float)/np.sqrt(len(b))]
    initial, _ = nnls(design, response)
    initial = initial/initial.sum() if initial.sum()>0 else np.full(4, .25)
    result = minimize(lambda w: np.sum((design@w-response)**2), initial, jac=lambda w: 2.*design.T@(design@w-response), bounds=[(0., 1.)]*4, constraints={'type':'eq', 'fun':lambda w:w.sum()-1., 'jac':lambda w:np.ones(4)}, method='SLSQP', options={'ftol':1e-10, 'maxiter':500})
    if not result.success: raise RuntimeError(result.message)
    weights = np.maximum(result.x, 0.)
    weights /= weights.sum()
    selectivity = SelectivityNNLS(seed+1000).fit(s[s_features], s['Observed selectivity (%)'], s['mean_x'], s['Experiment ID'])
    tx, ty, unpaired, estimated_s, latent_x = augmented_conversion_training(a, b, selectivity, x_features, s_features)
    estimators = [(name, member.fit(tx, ty)) for name, member in conversion_members(seed)]
    conversion = JointConversionNNLS(estimators, weights)
    model = StoichiometricNestedNNLSBlend(conversion, selectivity, x_features, s_features)
    model.inner_objective_ = float(result.fun)
    model.auxiliary_label_audit_ = pd.DataFrame({'Experiment ID': unpaired['Experiment ID'].to_numpy(), 'Observed H2 yield (%)':unpaired['Target value'].to_numpy(), 'Training-only predicted selectivity (%)':estimated_s, 'Latent conversion supervision (%)':latent_x})
    return model
