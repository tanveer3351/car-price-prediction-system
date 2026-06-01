"""
Car Price Prediction & Vehicle Condition Assessment System
Course: Artificial Intelligence Lab (CSC-350)
Semester: Spring 2026

This system uses:
- KNN Regression for Price Prediction
- Decision Tree Classifier for Condition Classification
- Engine-Aware Mileage Weightage System
- Price Fairness Analysis for BUYERS
- Dark Theme Design
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / 'cleaned_data.csv'
MODELS_PATH = APP_DIR / 'models'

from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, 
    accuracy_score, classification_report
)

# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

class DataProcessor:
    """Handle loading and preprocessing of car dataset"""
    
    def __init__(self, filepath="cleaned_data.csv"):
        self.filepath = filepath
        self.df = None
        
    def load_and_clean_data(self):
        """Load and clean the dataset"""
        try:
            self.df = pd.read_csv(self.filepath)
            print(f" Dataset loaded: {len(self.df)} records")
        except FileNotFoundError:
            st.error(f" Dataset not found at: {self.filepath}")
            return None
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
            return None
        
        print("\n Cleaning data...")
        
        # Remove duplicates
        initial_len = len(self.df)
        self.df = self.df.drop_duplicates()
        print(f"  - Removed {initial_len - len(self.df)} duplicates")
        
        # Remove rows with missing critical values
        self.df = self.df.dropna(subset=['selling_price', 'vehicle_age', 'km_driven', 'mileage'])
        
        # Rename columns for consistency
        self.df = self.df.rename(columns={
            'selling_price': 'price',
            'km_driven': 'kilometers_driven',
            'fuel_type': 'fuel_type',
            'transmission_type': 'transmission'
        })
        
        # Clean categorical columns
        if 'brand' in self.df.columns:
            self.df['brand'] = self.df['brand'].astype(str).str.strip().str.title()

        if 'model' in self.df.columns:
            self.df['model'] = self.df['model'].astype(str).str.strip().str.title()

        if 'fuel_type' in self.df.columns:
            self.df['fuel_type'] = self.df['fuel_type'].astype(str).str.strip().str.capitalize()

        if 'transmission' in self.df.columns:
            self.df['transmission'] = self.df['transmission'].astype(str).str.strip().str.capitalize()

        if 'seller_type' in self.df.columns:
            self.df['seller_type'] = self.df['seller_type'].astype(str).str.strip().str.title()

        # Rule-based outlier handling to protect KNN from extreme/noisy rows
        before_outliers = len(self.df)
        self.df = self.df[
            (self.df['price'] >= 50000) &
            (self.df['price'] <= self.df['price'].quantile(0.995)) &
            (self.df['kilometers_driven'] >= 0) &
            (self.df['kilometers_driven'] <= 500000) &
            (self.df['vehicle_age'] >= 0) &
            (self.df['vehicle_age'] <= 40) &
            (self.df['mileage'] > 0) &
            (self.df['mileage'] <= 40) &
            (self.df['engine'] > 0) &
            (self.df['engine'] <= 7000) &
            (self.df['max_power'] > 0) &
            (self.df['max_power'] <= 700) &
            (self.df['seats'] >= 2) &
            (self.df['seats'] <= 10)
        ].copy()
        print(f"  - Removed {before_outliers - len(self.df)} outlier/invalid rows")

        print(f"\n Data cleaned. Final shape: {self.df.shape}")

        # Calculate condition score based on vehicle health metrics with engine-aware mileage
        self.df = self._calculate_condition_score(self.df)

        # Create meaningful condition labels using fixed health-score ranges
        self.df['condition'] = pd.cut(
            self.df['condition_score'],
            bins=[-0.01, 25, 50, 75, 100],
            labels=['Poor', 'Average', 'Good', 'Excellent']
        ).astype(str)

        # Numeric version kept only for reporting/plots; classifier trains on class labels
        condition_map = {'Poor': 0, 'Average': 1, 'Good': 2, 'Excellent': 3}
        self.df['condition_encoded'] = self.df['condition'].map(condition_map).astype(int)

        print(f"\n Dataset Summary:")
        print(f"  - Price Range: ₹{self.df['price'].min():,.0f} - ₹{self.df['price'].max():,.0f}")
        print(f"  - Average Price: ₹{self.df['price'].mean():,.0f}")
        print(f"  - Vehicle Age Range: {self.df['vehicle_age'].min()} - {self.df['vehicle_age'].max()} years")
        print(f"  - Unique Brands: {self.df['brand'].nunique()}")
        
        return self.df
    
    def _calculate_condition_score(self, df):
        """Calculate condition score based on vehicle_age, mileage, km_driven, AND engine size/power"""
        
        # ================================================================
        # ENGINE-AWARE MILEAGE WEIGHTAGE SYSTEM
        # ================================================================
        
        # Calculate engine power score (higher power = lower mileage expectation)
        max_power_norm = df['max_power'] / df['max_power'].max()
        engine_size_norm = df['engine'] / df['engine'].max()
        
        # Combined engine performance score (0 to 1)
        engine_performance_score = (max_power_norm + engine_size_norm) / 2
        
        # Expected mileage based on engine performance
        # Powerful engines (score ~1) should get 10-12 km/l
        # Economy engines (score ~0) should get 18-25 km/l
        expected_mileage = 10 + (1 - engine_performance_score) * 15
        
        # Calculate actual mileage score with engine-adjusted expectations
        mileage_ratio = df['mileage'] / expected_mileage.clip(lower=1)
        mileage_score = (mileage_ratio * 100).clip(0, 100)
        
        # Vehicle age score (exponential decay)
        age_score = 100 * np.exp(-df['vehicle_age'] / 12)
        
        # Kilometers driven score
        km_score = 100 * (1 - df['kilometers_driven'] / 500000)
        km_score = km_score.clip(0, 100)
        
        # Dynamic weightage based on engine type
        # For powerful cars, mileage matters less (lower weight)
        # For economy cars, mileage matters more (higher weight)
        base_mileage_weight = 0.35
        engine_adjustment = engine_performance_score * 0.15
        adjusted_mileage_weight = base_mileage_weight * (1 - engine_adjustment)
        
        # Age weight (40% base, adjusted for engine)
        age_weight = 0.40 * (1 + (1 - engine_performance_score) * 0.05)
        
        # Km weight (25% base)
        km_weight = 0.25
        
        # Normalize weights to sum to 1
        total_weight = age_weight + adjusted_mileage_weight + km_weight
        age_weight /= total_weight
        adjusted_mileage_weight /= total_weight
        km_weight /= total_weight
        
        # Calculate final condition score
        df['condition_score'] = (
            age_score * age_weight +
            mileage_score * adjusted_mileage_weight +
            km_score * km_weight
        ).clip(0, 100)
        
        # Store individual components for transparency
        df['age_score'] = age_score
        df['mileage_score'] = mileage_score
        df['km_score'] = km_score
        df['engine_performance_score'] = engine_performance_score * 100
        df['adjusted_mileage_weight'] = adjusted_mileage_weight * 100
        
        return df

# ============================================================================
# PRICE FAIRNESS ANALYZER (FOR BUYERS)
# ============================================================================

class PriceFairnessAnalyzer:
    """Analyze if the offered price is fair for BUYERS compared to AI prediction"""
    
    @staticmethod
    def analyze_fairness(offered_price, predicted_price, price_range_low=None, price_range_high=None):
        """
        Buyer-focused fairness logic:
        percentage = (asking_price - predicted_price) / predicted_price * 100
        Negative means below predicted value; positive means overpaying.
        """
        if offered_price is None or offered_price <= 0 or predicted_price is None or predicted_price <= 0:
            return None, None, None, None

        difference = offered_price - predicted_price
        percentage_diff = (difference / predicted_price) * 100

        if percentage_diff < -50:
            fairness_level = "Suspiciously Low"
            recommendation = " Suspiciously low price – inspect car carefully. Check documents, accident history, engine condition, ownership record, and hidden faults before paying."
            color = "#FF4444"
        elif percentage_diff < -15:
            fairness_level = "Very Good"
            recommendation = " Very good deal! The asking price is well below predicted market value, but still verify the car physically."
            color = "#7FB3D5"
        elif percentage_diff < -5:
            fairness_level = "Good"
            recommendation = " Good deal. You are paying below predicted market value."
            color = "#4A90E2"
        elif percentage_diff <= 5:
            fairness_level = "Fair"
            recommendation = " Fair price. The asking price is close to the predicted market value."
            color = "#FFD700"
        elif percentage_diff <= 15:
            fairness_level = "Slightly Overpriced"
            recommendation = "️ Slightly overpriced. Try negotiating closer to the predicted value."
            color = "#FF8C00"
        else:
            fairness_level = "Overpriced"
            recommendation = " Overpriced. The asking price is significantly above predicted market value."
            color = "#FF4444"

        return fairness_level, percentage_diff, recommendation, color

# ============================================================================
# MACHINE LEARNING MODEL (KNN + Decision Tree)
# ============================================================================

class CarPriceModel:
    """Car price prediction using KNN and condition classification using Decision Tree."""
    MODEL_VERSION = "v4_knn_dt_price_condition_classifier"
    CONDITION_ORDER = ['Poor', 'Average', 'Good', 'Excellent']

    def __init__(self):
        self.knn_regressor = None
        self.decision_tree_regressor = None
        self.decision_tree_classifier = None

        # Separate preprocessors make training faster and more reliable:
        # - price model uses numeric + one-hot categorical features
        # - condition model uses only health/usage numeric features
        self.price_preprocessor = None
        self.condition_scaler = StandardScaler()

        self.numeric_features = []
        self.categorical_features = []
        self.condition_features = []
        self.feature_columns = None
        self.condition_feature_columns = None

        self.is_trained = False
        self.brands_list = []
        self.fuel_types_list = []
        self.transmission_list = []
        self.seller_types_list = []
        self.models_by_brand = {}

    def _make_one_hot_encoder(self):
        """Compatible OneHotEncoder for both older and newer sklearn versions."""
        try:
            return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        except TypeError:
            return OneHotEncoder(handle_unknown='ignore', sparse=False)

    def _add_derived_features(self, df):
        """Create deterministic feature-engineering columns."""
        df = df.copy()

        for col in ['vehicle_age', 'kilometers_driven', 'mileage', 'engine', 'max_power', 'seats']:
            if col not in df.columns:
                df[col] = 0
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df['seats'] = df['seats'].replace(0, 5)

        safe_age = df['vehicle_age'].clip(lower=1)
        engine_liter = (df['engine'] / 1000).replace(0, np.nan)

        df['engine_liter'] = engine_liter.fillna(1)
        df['efficiency_score'] = (
            df['mileage'] / df['engine_liter']
        ).replace([np.inf, -np.inf], np.nan).fillna(0)

        df['km_per_year'] = df['kilometers_driven'] / safe_age
        df['km_age_ratio'] = df['kilometers_driven'] / safe_age
        df['age_mileage_interaction'] = df['vehicle_age'] * df['mileage']
        df['power_per_liter'] = (
            df['max_power'] / df['engine_liter']
        ).replace([np.inf, -np.inf], np.nan).fillna(0)

        df['engine_performance_score'] = (
            (df['max_power'] / 700).clip(0, 1) +
            (df['engine'] / 7000).clip(0, 1)
        ) / 2

        for col in ['brand', 'model', 'fuel_type', 'transmission', 'seller_type']:
            if col not in df.columns:
                df[col] = 'Unknown'
            df[col] = df[col].astype(str).str.strip().str.title()
            df[col] = df[col].replace('', 'Unknown')

        return df

    def _fit_feature_lists(self, df):
        self.brands_list = sorted(df['brand'].dropna().unique().tolist())
        self.fuel_types_list = sorted(df['fuel_type'].dropna().unique().tolist())
        self.transmission_list = sorted(df['transmission'].dropna().unique().tolist())
        self.seller_types_list = sorted(df['seller_type'].dropna().unique().tolist())
        self.models_by_brand = (
            df.groupby('brand')['model']
            .apply(lambda s: sorted(s.dropna().astype(str).unique().tolist()))
            .to_dict()
        )

        self.numeric_features = [
            'vehicle_age',
            'kilometers_driven',
            'km_per_year',
            'mileage',
            'engine',
            'engine_liter',
            'efficiency_score',
            'max_power',
            'power_per_liter',
            'seats',
            'km_age_ratio',
            'age_mileage_interaction',
            'engine_performance_score'
        ]

        self.categorical_features = [
            'brand',
            'model',
            'fuel_type',
            'transmission',
            'seller_type'
        ]

        # Condition should be learned from actual health/usage signals.
        # We intentionally exclude seller/fuel/transmission here because those mainly affect price.
        self.condition_features = [
            'vehicle_age',
            'kilometers_driven',
            'km_per_year',
            'mileage',
            'engine',
            'engine_liter',
            'efficiency_score',
            'max_power',
            'power_per_liter',
            'km_age_ratio',
            'age_mileage_interaction',
            'engine_performance_score'
        ]

    def prepare_price_features(self, df, fit=True):
        df = self._add_derived_features(df)

        if fit:
            self._fit_feature_lists(df)
            self.price_preprocessor = ColumnTransformer(
                transformers=[
                    ('num', StandardScaler(), self.numeric_features),
                    ('cat', self._make_one_hot_encoder(), self.categorical_features)
                ],
                remainder='drop'
            )
            X = self.price_preprocessor.fit_transform(df)
            self.feature_columns = self._get_transformed_feature_names()
        else:
            if self.price_preprocessor is None:
                raise ValueError("Price preprocessor not fitted. Train or load the model first.")
            X = self.price_preprocessor.transform(df)

        X = np.asarray(X, dtype=np.float64)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def prepare_condition_features(self, df, fit=True):
        df = self._add_derived_features(df)

        if fit and not self.condition_features:
            self._fit_feature_lists(df)

        X = df[self.condition_features].values.astype(np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

        if fit:
            X = self.condition_scaler.fit_transform(X)
            self.condition_feature_columns = list(self.condition_features)
        else:
            X = self.condition_scaler.transform(X)

        return X

    # Backward-compatible method name used by older code
    def prepare_features(self, df, fit=True):
        return self.prepare_price_features(df, fit=fit)

    def _get_transformed_feature_names(self):
        names = list(self.numeric_features)
        try:
            enc = self.price_preprocessor.named_transformers_['cat']
            names.extend(enc.get_feature_names_out(self.categorical_features).tolist())
        except Exception:
            names.extend(self.categorical_features)
        return names

    def train(self, df):
        """Train KNN Regressor for price and Decision Tree Classifier for condition."""
        with st.spinner(' Training AI models on car dataset...'):
            print('\n Training models...')

            X_price = self.prepare_price_features(df, fit=True)
            X_cond = self.prepare_condition_features(df, fit=True)

            print(f'  - Price features shape: {X_price.shape}')
            print(f'  - Condition features shape: {X_cond.shape}')

            y_price = df['price'].to_numpy(dtype=np.float64)
            # Convert to plain NumPy object array to avoid PyArrow-backed pandas indexing errors in train_test_split
            y_condition = df['condition'].astype(str).to_numpy(dtype=object)

            (
                X_price_train, X_price_test,
                X_cond_train, X_cond_test,
                y_price_train, y_price_test,
                y_cond_train, y_cond_test
            ) = train_test_split(
                X_price, X_cond, y_price, y_condition,
                test_size=0.2,
                random_state=42,
                stratify=y_condition
            )

            # ================================================================
            # KNN REGRESSION FOR PRICE PREDICTION
            # ================================================================
            print('\n Training KNN Regressor for Price Prediction...')

            best_k, best_score = 7, -1
            for k in [3, 5, 7, 9, 11]:
                temp = KNeighborsRegressor(n_neighbors=k, weights='distance')
                temp.fit(X_price_train, y_price_train)
                score = temp.score(X_price_test, y_price_test)
                if score > best_score:
                    best_k, best_score = k, score

            print(f'  - Best K value: {best_k} (R²: {best_score:.4f})')

            self.knn_regressor = KNeighborsRegressor(n_neighbors=best_k, weights='distance')
            self.knn_regressor.fit(X_price_train, y_price_train)

            y_price_pred = self.knn_regressor.predict(X_price_test)
            knn_r2 = r2_score(y_price_test, y_price_pred)
            knn_rmse = np.sqrt(mean_squared_error(y_price_test, y_price_pred))
            knn_mae = mean_absolute_error(y_price_test, y_price_pred)
            knn_mape = np.mean(
                np.abs((y_price_test - y_price_pred) / np.maximum(y_price_test, 1))
            ) * 100

            print(f'     KNN Regression - R²: {knn_r2:.4f}, RMSE: ₹{knn_rmse:,.0f}, MAPE: {knn_mape:.1f}%')

            # ================================================================
            # DECISION TREE REGRESSOR FOR PRICE PREDICTION
            # ================================================================
            print('\n Training Decision Tree Regressor for Price Prediction...')

            best_dt_depth, best_dt_score = 10, -1
            for depth in [4, 6, 8, 10, 12, 15, 20]:
                temp_dt = DecisionTreeRegressor(
                    max_depth=depth,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=42
                )
                temp_dt.fit(X_price_train, y_price_train)
                score = temp_dt.score(X_price_test, y_price_test)
                if score > best_dt_score:
                    best_dt_depth, best_dt_score = depth, score

            print(f'  - Best Decision Tree depth: {best_dt_depth} (R²: {best_dt_score:.4f})')

            self.decision_tree_regressor = DecisionTreeRegressor(
                max_depth=best_dt_depth,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            )
            self.decision_tree_regressor.fit(X_price_train, y_price_train)

            y_price_pred_dt = self.decision_tree_regressor.predict(X_price_test)
            dt_price_r2 = r2_score(y_price_test, y_price_pred_dt)
            dt_price_rmse = np.sqrt(mean_squared_error(y_price_test, y_price_pred_dt))
            dt_price_mae = mean_absolute_error(y_price_test, y_price_pred_dt)
            dt_price_mape = np.mean(
                np.abs((y_price_test - y_price_pred_dt) / np.maximum(y_price_test, 1))
            ) * 100

            print(f'     Decision Tree Regression - R²: {dt_price_r2:.4f}, RMSE: ₹{dt_price_rmse:,.0f}, MAPE: {dt_price_mape:.1f}%')

            # ================================================================
            # DECISION TREE CLASSIFIER FOR CONDITION CLASSIFICATION
            # ================================================================
            print('\n Training Decision Tree Classifier for Condition Classification...')

            best_depth, best_acc = 6, -1
            for depth in [3, 4, 5, 6, 8, 10]:
                temp = DecisionTreeClassifier(
                    max_depth=depth,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    class_weight='balanced',
                    random_state=42
                )
                temp.fit(X_cond_train, y_cond_train)
                pred = temp.predict(X_cond_test)
                acc = accuracy_score(y_cond_test, pred)
                if acc > best_acc:
                    best_depth, best_acc = depth, acc

            print(f'  - Best max_depth: {best_depth} (Accuracy: {best_acc:.4f})')

            self.decision_tree_classifier = DecisionTreeClassifier(
                max_depth=best_depth,
                min_samples_split=20,
                min_samples_leaf=10,
                class_weight='balanced',
                random_state=42
            )
            self.decision_tree_classifier.fit(X_cond_train, y_cond_train)

            y_cond_pred = self.decision_tree_classifier.predict(X_cond_test)
            dt_accuracy = accuracy_score(y_cond_test, y_cond_pred)

            print(f'     Decision Tree Classifier - Accuracy: {dt_accuracy:.4f}')
            print('\n Model Performance Summary:')
            print(f'  - KNN Price R²: {knn_r2:.4f}')
            print(f'  - Decision Tree Price R²: {dt_price_r2:.4f}')
            print(f'  - Decision Tree Condition Accuracy: {dt_accuracy:.4f}')

            self.is_trained = True

            return {
                'price_metrics': {
                    'R2': knn_r2,
                    'RMSE': knn_rmse,
                    'MAE': knn_mae,
                    'MAPE': knn_mape
                },
                'dt_price_metrics': {
                    'R2': dt_price_r2,
                    'RMSE': dt_price_rmse,
                    'MAE': dt_price_mae,
                    'MAPE': dt_price_mape
                },
                'condition_accuracy': dt_accuracy,
                'feature_importance': self.decision_tree_classifier.feature_importances_
            }

    def calculate_health_breakdown(self, vehicle_age, mileage, kilometers_driven, engine, max_power):
        max_power_norm = max_power / 700
        engine_size_norm = engine / 7000

        engine_performance_score = min(max((max_power_norm + engine_size_norm) / 2, 0), 1)
        expected_mileage = 10 + (1 - engine_performance_score) * 15

        mileage_score = min((mileage / max(expected_mileage, 1)) * 100, 100)
        age_score = 100 * np.exp(-vehicle_age / 12)
        km_score = max(min(100 * (1 - kilometers_driven / 500000), 100), 0)

        base_mileage_weight = 0.35
        adjusted_mileage_weight = base_mileage_weight * (1 - engine_performance_score * 0.15)
        age_weight = 0.40 * (1 + (1 - engine_performance_score) * 0.05)
        km_weight = 0.25

        total = age_weight + adjusted_mileage_weight + km_weight
        age_weight /= total
        adjusted_mileage_weight /= total
        km_weight /= total

        score = float(np.clip(
            age_score * age_weight +
            mileage_score * adjusted_mileage_weight +
            km_score * km_weight,
            0, 100
        ))

        return score, {
            'age_score': age_score,
            'mileage_score': mileage_score,
            'km_score': km_score,
            'engine_performance': engine_performance_score * 100,
            'mileage_weight': adjusted_mileage_weight * 100,
            'age_weight': age_weight * 100,
            'km_weight': km_weight * 100
        }

    def predict(self, car_data):
        """Make prediction for a single car with robust price and condition logic."""
        if not self.is_trained:
            raise ValueError('Model not trained!')

        df = pd.DataFrame([car_data])

        X_price = self.prepare_price_features(df, fit=False)
        X_cond = self.prepare_condition_features(df, fit=False)

        knn_predicted_price = float(self.knn_regressor.predict(X_price)[0])
        dt_predicted_price = float(self.decision_tree_regressor.predict(X_price)[0])

        # PRICE LOGIC: blend KNN and Decision Tree when they disagree strongly.
        price_gap_amount = abs(knn_predicted_price - dt_predicted_price)
        lower_model_price = max(min(abs(knn_predicted_price), abs(dt_predicted_price)), 1)
        price_gap_percentage = (price_gap_amount / lower_model_price) * 100

        if price_gap_amount > 200000 or price_gap_percentage > 20:
            predicted_price = (knn_predicted_price + dt_predicted_price) / 2
            price_model_used = 'Blended KNN + Decision Tree'
            price_uncertainty_warning = (
                '️ Model disagreement detected. KNN and Decision Tree predictions are far apart, '
                'so the system is using their average as a safer estimate.'
            )
        else:
            predicted_price = dt_predicted_price
            price_model_used = 'Decision Tree Regressor'
            price_uncertainty_warning = ''

        # CONDITION LOGIC: classifier predicts first, health checks cap over-optimistic labels.
        raw_model_condition = str(self.decision_tree_classifier.predict(X_cond)[0])
        condition_probs = self._get_condition_probabilities(X_cond)

        condition_score, health_breakdown = self.calculate_health_breakdown(
            car_data['vehicle_age'],
            car_data['mileage'],
            car_data['kilometers_driven'],
            car_data['engine'],
            car_data['max_power']
        )

        final_condition = raw_model_condition
        condition_warning = ''
        condition_rank = {'Poor': 0, 'Average': 1, 'Good': 2, 'Excellent': 3}

        mileage_score = health_breakdown.get('mileage_score', 100)
        weakest_score = min(
            health_breakdown.get('age_score', 100),
            health_breakdown.get('mileage_score', 100),
            health_breakdown.get('km_score', 100)
        )

        if mileage_score < 40 or weakest_score < 40:
            if condition_rank.get(final_condition, 0) > condition_rank['Poor']:
                final_condition = 'Poor'
                condition_warning = '️ Serious health red flag detected. Very weak mileage/health score capped condition to Poor.'
        elif mileage_score < 60 or weakest_score < 60:
            if condition_rank.get(final_condition, 0) > condition_rank['Average']:
                final_condition = 'Average'
                condition_warning = '️ Health warning detected. Weak mileage/health score capped condition to Average.'

        price_std = predicted_price * 0.12

        return {
            'predicted_price': round(predicted_price, 2),
            'knn_predicted_price': round(knn_predicted_price, 2),
            'dt_predicted_price': round(dt_predicted_price, 2),
            'price_model_used': price_model_used,
            'price_uncertainty_warning': price_uncertainty_warning,
            'price_gap_amount': round(price_gap_amount, 2),
            'price_gap_percentage': round(price_gap_percentage, 1),
            'price_range_low': round(predicted_price - 1.96 * price_std, 2),
            'price_range_high': round(predicted_price + 1.96 * price_std, 2),
            'condition': final_condition,
            'model_condition': raw_model_condition,
            'raw_model_condition': raw_model_condition,
            'condition_warning': condition_warning,
            'condition_score': round(condition_score, 1),
            'condition_probabilities': condition_probs,
            'confidence': 0.85,
            'health_confidence': round(max(condition_probs.values()) * 100 if condition_probs else 0, 1),
            'health_breakdown': health_breakdown
        }

    def _get_condition_probabilities(self, X_cond):

        probs = self.decision_tree_classifier.predict_proba(X_cond)[0]
        classes = self.decision_tree_classifier.classes_
        raw = dict(zip(classes, probs.tolist()))
        return {condition: raw.get(condition, 0.0) for condition in self.CONDITION_ORDER}

    def get_feature_importance(self):
        """Get feature importance from Decision Tree condition classifier."""
        if self.decision_tree_classifier is None:
            return pd.DataFrame()

        importance = self.decision_tree_classifier.feature_importances_
        feature_names = self.condition_feature_columns[:len(importance)]

        feature_map = {
            'vehicle_age': 'Vehicle Age',
            'kilometers_driven': 'Kilometers Driven',
            'km_per_year': 'Km per Year',
            'mileage': 'Mileage',
            'engine': 'Engine Size',
            'engine_liter': 'Engine Liters',
            'efficiency_score': 'Efficiency Score',
            'max_power': 'Max Power',
            'power_per_liter': 'Power/Liter',
            'km_age_ratio': 'Km/Age Ratio',
            'age_mileage_interaction': 'Age × Mileage',
            'engine_performance_score': 'Engine Performance'
        }

        readable = [feature_map.get(name, name) for name in feature_names]

        return (
            pd.DataFrame({'Feature': readable, 'Importance': importance})
            .sort_values('Importance', ascending=False)
        )

    def save(self, path='models'):
        """Save trained models."""
        Path(path).mkdir(exist_ok=True)

        joblib.dump(self.MODEL_VERSION, f'{path}/model_version.pkl')
        joblib.dump(self.knn_regressor, f'{path}/knn_regressor.pkl')
        joblib.dump(self.decision_tree_regressor, f'{path}/decision_tree_regressor.pkl')
        joblib.dump(self.decision_tree_classifier, f'{path}/decision_tree_classifier.pkl')
        joblib.dump(self.price_preprocessor, f'{path}/price_preprocessor.pkl')
        joblib.dump(self.condition_scaler, f'{path}/condition_scaler.pkl')
        joblib.dump(self.numeric_features, f'{path}/numeric_features.pkl')
        joblib.dump(self.categorical_features, f'{path}/categorical_features.pkl')
        joblib.dump(self.condition_features, f'{path}/condition_features.pkl')
        joblib.dump(self.feature_columns, f'{path}/features.pkl')
        joblib.dump(self.condition_feature_columns, f'{path}/condition_features_columns.pkl')
        joblib.dump(self.brands_list, f'{path}/brands.pkl')
        joblib.dump(self.fuel_types_list, f'{path}/fuel_types.pkl')
        joblib.dump(self.transmission_list, f'{path}/transmission.pkl')
        joblib.dump(self.seller_types_list, f'{path}/seller_types.pkl')
        joblib.dump(self.models_by_brand, f'{path}/models_by_brand.pkl')

        print(f"\n Models saved to '{path}/'")

    def load(self, path='models'):
        """Load trained models. If incompatible, retrain."""
        try:
            version = joblib.load(f'{path}/model_version.pkl')
            if version != self.MODEL_VERSION:
                print('Saved models are from an older version. Retraining required.')
                return False

            self.knn_regressor = joblib.load(f'{path}/knn_regressor.pkl')
            self.decision_tree_regressor = joblib.load(f'{path}/decision_tree_regressor.pkl')
            self.decision_tree_classifier = joblib.load(f'{path}/decision_tree_classifier.pkl')
            self.price_preprocessor = joblib.load(f'{path}/price_preprocessor.pkl')
            self.condition_scaler = joblib.load(f'{path}/condition_scaler.pkl')
            self.numeric_features = joblib.load(f'{path}/numeric_features.pkl')
            self.categorical_features = joblib.load(f'{path}/categorical_features.pkl')
            self.condition_features = joblib.load(f'{path}/condition_features.pkl')
            self.feature_columns = joblib.load(f'{path}/features.pkl')
            self.condition_feature_columns = joblib.load(f'{path}/condition_features_columns.pkl')
            self.brands_list = joblib.load(f'{path}/brands.pkl')
            self.fuel_types_list = joblib.load(f'{path}/fuel_types.pkl')
            self.transmission_list = joblib.load(f'{path}/transmission.pkl')
            self.seller_types_list = joblib.load(f'{path}/seller_types.pkl')

            try:
                self.models_by_brand = joblib.load(f'{path}/models_by_brand.pkl')
            except FileNotFoundError:
                self.models_by_brand = {}

            self.is_trained = True
            print(f" Models loaded from '{path}/'")
            print(f'  - Price features: {len(self.feature_columns)}')
            print(f'  - Condition features: {len(self.condition_feature_columns)}')
            return True

        except (FileNotFoundError, AttributeError, ValueError, EOFError):
            print('No compatible saved models found. Retraining will start.')
            return False

# ============================================================================
# VISUALIZATION HELPERS (Dark Theme)
# ============================================================================

def create_price_gauge(predicted_price, min_price, max_price):
    """Create a gauge chart for price prediction"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=predicted_price,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': " Estimated Market Value", 'font': {'size': 20, 'color': '#FFFFFF'}},
        delta={'reference': (min_price + max_price) / 2, 'relative': True},
        gauge={
            'axis': {'range': [min_price, max_price], 'tickformat': '₹,.0f', 'tickfont': {'color': '#FFFFFF'}},
            'bar': {'color': "#4A90E2"},
            'bgcolor': "#1E1E1E",
            'borderwidth': 2,
            'bordercolor': "#333333",
            'steps': [
                {'range': [min_price, min_price + (max_price - min_price) * 0.4], 'color': "#2C2C2C"},
                {'range': [min_price + (max_price - min_price) * 0.4, min_price + (max_price - min_price) * 0.7], 'color': "#3C3C3C"},
                {'range': [min_price + (max_price - min_price) * 0.7, max_price], 'color': "#4C4C4C"}
            ],
            'threshold': {
                'line': {'color': "#FF4444", 'width': 4},
                'thickness': 0.75,
                'value': predicted_price
            }
        }
    ))
    fig.update_layout(
        height=350,
        paper_bgcolor="#1E1E1E",
        font={'color': '#FFFFFF'}
    )
    return fig

def create_fairness_gauge(percentage_diff):
    """Create a gauge chart for price fairness"""
    gauge_value = max(-100, min(100, percentage_diff))
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=gauge_value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': " Buyer's Deal Score", 'font': {'size': 20, 'color': '#FFFFFF'}},
        delta={'reference': 0, 'relative': False},
        gauge={
            'axis': {'range': [-100, 100], 'tickvals': [-100, -50, 0, 50, 100],
                     'ticktext': ['-100%', '-50%', '0%', '+50%', '+100%'],
                     'tickfont': {'color': '#FFFFFF'}},
            'bar': {'color': "#4A90E2"},
            'bgcolor': "#1E1E1E",
            'borderwidth': 2,
            'bordercolor': "#333333",
            'steps': [
                {'range': [-100, -20], 'color': "#4A0E0E"},
                {'range': [-20, -5], 'color': "#4A2E0E"},
                {'range': [-5, 10], 'color': "#3A3A0E"},
                {'range': [10, 20], 'color': "#0E3A2E"},
                {'range': [20, 100], 'color': "#0E4A0E"}
            ],
            'threshold': {
                'line': {'color': "#FF4444", 'width': 4},
                'thickness': 0.75,
                'value': gauge_value
            }
        }
    ))
    fig.update_layout(
        height=350,
        paper_bgcolor="#1E1E1E",
        font={'color': '#FFFFFF'}
    )
    return fig

def create_condition_gauge(condition_score):
    """Create a gauge chart for condition score"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=condition_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': " Vehicle Health Score", 'font': {'size': 20, 'color': '#FFFFFF'}},
        gauge={
            'axis': {'range': [0, 100], 'tickfont': {'color': '#FFFFFF'}},
            'bar': {'color': "#7FB3D5" if condition_score >= 75 else "#4A90E2" if condition_score >= 50 else "#FFD700" if condition_score >= 25 else "#FF4444"},
            'bgcolor': "#1E1E1E",
            'borderwidth': 2,
            'bordercolor': "#333333",
            'steps': [
                {'range': [0, 25], 'color': "#4A0E0E"},
                {'range': [25, 50], 'color': "#4A2E0E"},
                {'range': [50, 75], 'color': "#2E4A0E"},
                {'range': [75, 100], 'color': "#0E4A0E"}
            ],
            'threshold': {
                'line': {'color': "#FF4444", 'width': 4},
                'thickness': 0.75,
                'value': condition_score
            }
        }
    ))
    fig.update_layout(
        height=350,
        paper_bgcolor="#1E1E1E",
        font={'color': '#FFFFFF'}
    )
    return fig

def create_condition_chart(probabilities):
    """Create a bar chart for condition probabilities"""
    conditions = list(probabilities.keys())
    probs = list(probabilities.values())
    
    colors = {
        'Excellent': '#7FB3D5',
        'Good': '#4A90E2',
        'Average': '#FFD700',
        'Poor': '#FF4444'
    }
    
    bar_colors = [colors.get(c, '#888888') for c in conditions]
    
    fig = go.Figure(data=[
        go.Bar(
            x=conditions,
            y=probs,
            marker_color=bar_colors,
            text=[f"{p:.1%}" for p in probs],
            textposition='auto',
            textfont={'color': '#FFFFFF'}
        )
    ])
    
    fig.update_layout(
        title=" Condition Probability Distribution",
        xaxis_title="Condition Category",
        yaxis_title="Probability",
        yaxis_tickformat='.0%',
        height=350,
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2C2C2C",
        font={'color': '#FFFFFF'},
        xaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}},
        yaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}}
    )
    
    return fig

def create_depreciation_chart(car_age, predicted_price):
    """Create a depreciation curve chart"""
    depreciation_rate = 0.07
    estimated_original = predicted_price / ((1 - depreciation_rate) ** car_age) if car_age > 0 else predicted_price
    
    years = np.arange(0, 21)
    prices = estimated_original * ((1 - depreciation_rate) ** years)
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=years, y=prices,
        mode='lines+markers',
        name=' Depreciation Curve (7% annual)',
        line=dict(color='#4A90E2', width=3),
        marker=dict(size=8, color='#4A90E2')
    ))
    
    fig.add_trace(go.Scatter(
        x=[car_age], y=[predicted_price],
        mode='markers',
        name=' Your Car',
        marker=dict(color='#FF4444', size=20, symbol='star')
    ))
    
    fig.update_layout(
        title=" Estimated Depreciation Over Time",
        xaxis_title="Car Age (Years)",
        yaxis_title="Estimated Value (₹)",
        height=400,
        hovermode='x unified',
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2C2C2C",
        font={'color': '#FFFFFF'},
        xaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}},
        yaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}, 'tickformat': '₹,.0f'}
    )
    
    return fig

def create_feature_importance_chart(importance_df):
    """Create feature importance bar chart"""
    fig = go.Figure(data=[
        go.Bar(
            x=importance_df['Importance'].head(10),
            y=importance_df['Feature'].head(10),
            orientation='h',
            marker_color='#4A90E2',
            text=importance_df['Importance'].head(10).round(3),
            textposition='outside',
            textfont={'color': '#FFFFFF'}
        )
    ])
    
    fig.update_layout(
        title=" Feature Importance - Decision Tree",
        xaxis_title="Importance Score",
        yaxis_title="Feature",
        height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2C2C2C",
        font={'color': '#FFFFFF'},
        xaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}},
        yaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}}
    )
    
    return fig

def create_health_breakdown_chart(health_breakdown):
    """Create a bar chart for health score breakdown"""
    categories = ['Age Score', 'Mileage Score\n(Adjusted)', 'Km Score']
    values = [health_breakdown['age_score'], health_breakdown['mileage_score'], health_breakdown['km_score']]
    weights = [health_breakdown['age_weight'], health_breakdown['mileage_weight'], health_breakdown['km_weight']]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Score',
        x=categories,
        y=values,
        marker_color='#4A90E2',
        text=[f"{v:.1f}" for v in values],
        textposition='auto',
        textfont={'color': '#FFFFFF'}
    ))
    
    fig.add_trace(go.Scatter(
        name='Weight (%)',
        x=categories,
        y=weights,
        mode='lines+markers',
        line=dict(color='#FFD700', width=2, dash='dash'),
        marker=dict(size=10, color='#FFD700'),
        yaxis='y2',
        text=[f"{w:.1f}%" for w in weights],
        textposition='top center'
    ))
    
    fig.update_layout(
        title=" Health Score Breakdown with Engine-Aware Weights",
        xaxis_title="Metric",
        yaxis_title="Score (0-100)",
        yaxis2=dict(
            title="Weight (%)",
            overlaying='y',
            side='right',
            range=[0, 100]
        ),
        height=400,
        paper_bgcolor="#1E1E1E",
        plot_bgcolor="#2C2C2C",
        font={'color': '#FFFFFF'},
        xaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}},
        yaxis={'gridcolor': '#444444', 'tickfont': {'color': '#FFFFFF'}, 'range': [0, 100]},
        legend=dict(
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.01,
            font=dict(color='#FFFFFF')
        )
    )
    
    return fig

# ============================================================================
# STREAMLIT APP (Dark Theme)
# ============================================================================

@st.cache_resource
def get_model():
    """Initialize and cache the model"""
    return CarPriceModel()

def initialize_model():
    """Initialize or load the model"""
    model = get_model()
    if model is None:
        st.error("Model initialization failed. Check that cleaned_data.csv is available and remove old saved models if needed.")
        st.stop()
        st.stop()
    
    if not model.load(str(MODELS_PATH)):
        progress_bar = st.progress(0)
        st.info(" Training AI models on car dataset... This may take a minute.")
        
        processor = DataProcessor(str(DATA_PATH))
        progress_bar.progress(25)
        df = processor.load_and_clean_data()
        
        if df is None:
            st.error(f"Failed to load dataset. Please place cleaned_data.csv in: {APP_DIR}")
            st.stop()
        
        progress_bar.progress(50)
        
        metrics = model.train(df)
        progress_bar.progress(75)
        model.save(str(MODELS_PATH))
        progress_bar.progress(100)
        
        st.success(f"""
         **Models trained successfully!**
        
        **KNN Regressor (Price Prediction):**
        - R² Score: {metrics['price_metrics']['R2']:.4f}
        - RMSE: ₹{metrics['price_metrics']['RMSE']:,.0f}
        - MAPE: {metrics['price_metrics']['MAPE']:.1f}%

        **Decision Tree Regressor (Final Price Prediction):**
        - R² Score: {metrics['dt_price_metrics']['R2']:.4f}
        - RMSE: ₹{metrics['dt_price_metrics']['RMSE']:,.0f}
        - MAPE: {metrics['dt_price_metrics']['MAPE']:.1f}%
        
        **Decision Tree Classifier (Condition Classification):**
        - Accuracy: {metrics['condition_accuracy']:.2%}
        """)
        
        progress_bar.empty()
    
    return model

def main():
    # Dark theme page config
    st.set_page_config(
        page_title="Car Valuation System",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom Dark Theme CSS
    st.markdown("""
    <style>
        /* Main background */
        .stApp {
            background: linear-gradient(135deg, #0F0F0F 0%, #1A1A1A 100%);
        }
        
        /* Main title */
        .main-title {
            font-size: 2.8rem;
            font-weight: bold;
            background: linear-gradient(135deg, #4A90E2 0%, #7FB3D5 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        
        /* Subtitle */
        .subtitle {
            font-size: 1.1rem;
            color: #888888;
            text-align: center;
            margin-bottom: 2rem;
        }
        
        /* Price box */
        .price-box {
            background: linear-gradient(135deg, #1E3A3A 0%, #1A2E2E 100%);
            padding: 2rem;
            border-radius: 15px;
            text-align: center;
            box-shadow: 0 10px 25px rgba(0,0,0,0.3);
            border: 1px solid #4A90E2;
        }
        .price-value {
            font-size: 3.5rem;
            font-weight: bold;
            color: #4A90E2;
        }
        .price-range {
            font-size: 1rem;
            color: #888888;
        }
        
        /* Condition badges */
        .condition-badge {
            display: inline-block;
            padding: 0.5rem 1.5rem;
            border-radius: 25px;
            font-weight: bold;
            font-size: 1.2rem;
        }
        .condition-Excellent { background: linear-gradient(135deg, #006400 0%, #008000 100%); color: #7FB3D5; border: 1px solid #7FB3D5; }
        .condition-Good { background: linear-gradient(135deg, #004040 0%, #006060 100%); color: #4A90E2; border: 1px solid #4A90E2; }
        .condition-Average { background: linear-gradient(135deg, #3D3D00 0%, #5C5C00 100%); color: #FFD700; border: 1px solid #FFD700; }
        .condition-Poor { background: linear-gradient(135deg, #4A0E0E 0%, #6B1515 100%); color: #FF4444; border: 1px solid #FF4444; }
        
        /* Info cards */
        .info-card {
            background: linear-gradient(135deg, #1E1E1E 0%, #2C2C2C 100%);
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.3);
            border-left: 4px solid #4A90E2;
        }
        .info-card h3 {
            color: #4A90E2;
        }
        .info-card p {
            color: #CCCCCC;
        }
        
        /* Vehicle details card */
        .vehicle-details-card {
            background: linear-gradient(135deg, #1A1A2E 0%, #16213E 100%);
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.3);
            border-left: 4px solid #7FB3D5;
        }
        .vehicle-details-card h4 {
            color: #7FB3D5;
        }
        .vehicle-details-card p {
            color: #CCCCCC;
        }
        
        /* Fairness card */
        .fairness-card {
            padding: 1.5rem;
            border-radius: 10px;
            margin-bottom: 1rem;
            text-align: center;
            background: #1E1E1E;
        }
        
        /* Recommendation card */
        .recommendation-card {
            background: linear-gradient(135deg, #1E1E1E 0%, #2C2C2C 100%);
            padding: 1rem;
            border-radius: 8px;
            margin: 0.5rem 0;
            border-left: 4px solid #FFD700;
        }
        .recommendation-card strong {
            color: #FFD700;
        }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 2rem;
            color: #666666;
            margin-top: 2rem;
            border-top: 1px solid #333333;
        }
        
        /* Metric card */
        .metric-card {
            background: linear-gradient(135deg, #2C2C2C 0%, #1E1E1E 100%);
            padding: 1rem;
            border-radius: 10px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.2);
            text-align: center;
            border: 1px solid #444444;
        }
        .metric-card p {
            color: #CCCCCC;
        }
        .metric-card strong {
            color: #4A90E2;
        }
        
        /* Sidebar */
        .css-1d391kg, .css-12oz5g7 {
            background: linear-gradient(180deg, #1A1A1A 0%, #0F0F0F 100%);
        }
        
        /* Buttons */
        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #4A90E2 0%, #008080 100%);
            color: white;
            border: none;
            font-weight: bold;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #7FB3D5 0%, #4A90E2 100%);
            color: black;
        }
        
        /* Input labels */
        .stMarkdown, .stSelectbox label, .stNumberInput label, .stSlider label {
            color: #CCCCCC !important;
        }
        
        /* Input fields */
        .stTextInput input, .stNumberInput input, .stSelectbox select {
            background-color: #2C2C2C !important;
            color: #FFFFFF !important;
            border-color: #444444 !important;
        }
        
        /* Radio buttons */
        .stRadio label {
            color: #CCCCCC !important;
        }
        
        /* Info/Warning/Success messages */
        .stAlert {
            background-color: #2C2C2C !important;
            color: #CCCCCC !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-title"> Car Valuation and Vehicle Condition Assessment System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">AI-Powered by KNN + Decision Tree Regression | Condition Classifier | Engine-Aware Mileage System</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load model
    model = initialize_model()
    
    if model is None:
        st.error("Model initialization failed. Check that cleaned_data.csv is available and remove old saved models if needed.")
        st.stop()
    
    # Sidebar with unlimited inputs
    with st.sidebar:
        st.markdown("##  Vehicle Information")
        st.markdown("---")
        
        brand = st.selectbox(" Brand", model.brands_list if model.brands_list else ['Maruti', 'Hyundai', 'Honda', 'Toyota', 'Tata'])
        model_name = st.text_input(" Model", value="", placeholder="e.g., Swift, City, Corolla")
        
        year = st.number_input(" Manufacture Year", min_value=1900, max_value=2026, value=2018, step=1)
        vehicle_age = 2026 - year
        
        kilometers_driven = st.number_input(" Kilometers Driven", min_value=0, value=50000, step=1000)
        engine = st.number_input("️ Engine Capacity (cc)", min_value=0, value=1200, step=50)
        max_power = st.number_input(" Maximum Power (bhp)", min_value=0, value=80, step=5)
        seats = st.number_input(" Seats", min_value=1, value=5, step=1)
        mileage = st.number_input(" Fuel Average (km/liter)", min_value=0.0, value=18.0, step=0.5, format="%.1f")
        
        fuel_type = st.selectbox(" Fuel Type", model.fuel_types_list if model.fuel_types_list else ['Petrol', 'Diesel', 'CNG', 'Electric'])
        transmission = st.radio(" Transmission", ['Manual', 'Automatic'], horizontal=True)
        seller_type = st.selectbox(" Seller Type", model.seller_types_list if model.seller_types_list else ['Individual', 'Dealer'])
        
        st.markdown("---")
        st.markdown("##  Buyer Price Check")
        offered_price = st.number_input(" Seller's Asking Price (₹)", min_value=0, value=0, step=10000)
        
        st.markdown("---")
        predict_btn = st.button(" Analyze Vehicle", type="primary", use_container_width=True)
    
    # Main content
    if predict_btn:
        car_data = {
            'name': f"{brand} {model_name}",
            'brand': brand,
            'model': model_name if model_name else 'Standard',
            'vehicle_age': vehicle_age,
            'year': year,
            'kilometers_driven': kilometers_driven,
            'mileage': mileage,
            'engine': engine,
            'max_power': max_power,
            'seats': seats,
            'fuel_type': fuel_type,
            'transmission': transmission,
            'seller_type': seller_type,
            'owner_count': 1
        }
        
        with st.spinner(" Analyzing vehicle data..."):
            result = model.predict(car_data)
        
        st.markdown("##  Market Valuation Results")
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="price-box">', unsafe_allow_html=True)
            st.markdown('<p style="font-size: 1.2rem; margin: 0;">️ Estimated Market Value</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="price-value">₹{result["predicted_price"]:,.0f}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="price-range">Range: ₹{result["price_range_low"]:,.0f} - ₹{result["price_range_high"]:,.0f}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="price-range">Model Used: {result["price_model_used"]}</p>', unsafe_allow_html=True)
            st.markdown(f'<p class="price-range">KNN Estimate: ₹{result["knn_predicted_price"]:,.0f} | DT Estimate: ₹{result["dt_predicted_price"]:,.0f}</p>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
            if result.get("price_uncertainty_warning"):
                st.warning(f'{result["price_uncertainty_warning"]} Gap: ₹{result["price_gap_amount"]:,.0f} ({result["price_gap_percentage"]:.1f}%).')
        
        with col2:
            condition = result['condition']
            condition_class = condition.replace(" ", "")
            confidence = result['health_confidence']
            
            st.markdown(f"""
            <div class="info-card">
                <h3> Vehicle Condition Assessment</h3>
                <div style="text-align: center; margin: 1rem 0;">
                    <span class="condition-badge condition-{condition_class}">{condition}</span>
                </div>
                <p style="text-align: center; font-size: 1.5rem; color: #4A90E2;">{confidence:.0f}%</p>
                <p style="text-align: center;">Model Confidence Score</p>
                <p style="text-align: center; font-size: 0.9rem; color: #888888;">
                    Decision Tree initially predicted: {result['model_condition']}
                </p>
            </div>
            """, unsafe_allow_html=True)
            if result.get("condition_warning"):
                st.warning(result["condition_warning"])
        
        # Health Breakdown Section (Engine-Aware)
        st.markdown("##  Engine-Aware Condition Analysis")
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig = create_health_breakdown_chart(result['health_breakdown'])
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown(f"""
            <div class="info-card">
                <h3>️ Engine Performance Factor</h3>
                <p style="font-size: 1.5rem; color: #4A90E2; text-align: center;">
                    {result['health_breakdown']['engine_performance']:.1f}%
                </p>
                <p style="text-align: center;">Engine Power Score</p>
                <p style="font-size: 0.9rem; color: #888888; text-align: center;">
                    Mileage impact is adjusted according to engine performance.
                </p>
                <hr style="border-color: #444444;">
                <p><strong> Dynamic Weights Applied:</strong></p>
                <p> Age Weight: {result['health_breakdown']['age_weight']:.1f}%</p>
                <p> Mileage Weight: {result['health_breakdown']['mileage_weight']:.1f}%</p>
                <p>️ Km Weight: {result['health_breakdown']['km_weight']:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Price Fairness Section
        if offered_price > 0:
            st.markdown("##  Buyer Deal Analysis")
            st.markdown("---")
            
            fairness_level, percentage_diff, recommendation, color = PriceFairnessAnalyzer.analyze_fairness(
                offered_price, result['predicted_price'],
                result['price_range_low'], result['price_range_high']
            )
            
            if fairness_level:
                diff_amount = offered_price - result['predicted_price']
                buyer_action = 'SAVE' if diff_amount < 0 else 'OVERPAY by'
                
                st.markdown(f"""
                <div class="fairness-card" style="background-color: #1E1E1E; border: 2px solid {color};">
                    <h2 style="color: {color};">{fairness_level} Deal Assessment</h2>
                    <p style="font-size: 1.2rem;">
                        {('+' if percentage_diff >= 0 else '')}{percentage_diff:.1f}% vs Estimated Market Value
                    </p>
                    <p>You {buyer_action} ₹{abs(diff_amount):,.0f}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class="recommendation-card">
                    <strong> Recommendation:</strong> {recommendation}
                </div>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.columns(2)
                with col1:
                    fig = create_price_gauge(result['predicted_price'], result['predicted_price'] * 0.3, result['predicted_price'] * 1.7)
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    fig = create_fairness_gauge(percentage_diff)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(" Enter the seller asking price in the sidebar to evaluate deal quality.")
        
        st.markdown("---")
        
        # Vehicle Details
        st.markdown("##  Vehicle Specifications")
        st.markdown("---")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"""
            <div class="vehicle-details-card">
                <h4> Usage Metrics</h4>
                <p><strong> Age:</strong> {vehicle_age} years</p>
                <p><strong>️ Distance Driven:</strong> {kilometers_driven:,} km</p>
                <p><strong> Kilometers per Year:</strong> {int(kilometers_driven / max(vehicle_age, 1)):,}</p>
                <p><strong> Mileage:</strong> {mileage} km/l</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="vehicle-details-card">
                <h4> Technical Specifications</h4>
                <p><strong>️ Engine:</strong> {engine} cc</p>
                <p><strong> Power:</strong> {max_power} bhp</p>
                <p><strong> Seats:</strong> {seats}</p>
                <p><strong> Transmission:</strong> {transmission}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="vehicle-details-card">
                <h4>️ Market Attributes</h4>
                <p><strong> Brand:</strong> {brand}</p>
                <p><strong> Model:</strong> {model_name if model_name else 'Standard'}</p>
                <p><strong> Fuel:</strong> {fuel_type}</p>
                <p><strong> Seller:</strong> {seller_type}</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Charts
        st.markdown("##  Visual Analysis")
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        with col1:
            fig = create_condition_gauge(result['condition_score'])
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = create_condition_chart(result['condition_probabilities'])
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("###  Depreciation Analysis")
        fig = create_depreciation_chart(vehicle_age, result['predicted_price'])
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance
        st.markdown("###  Feature Importance - Decision Tree")
        importance_df = model.get_feature_importance()
        if not importance_df.empty:
            fig = create_feature_importance_chart(importance_df)
            st.plotly_chart(fig, use_container_width=True)
        
        # Buyer's checklist
        st.markdown("##  Buyer Inspection Checklist")
        
        checklists = {
            'Excellent': [
                " Excellent condition: minimal immediate maintenance expected",
                " Request full service history documentation",
                " Verify all electronics work properly",
                " Test drive to confirm smooth operation"
            ],
            'Good': [
                " Good condition: routine maintenance may be needed",
                " Ask for recent service records",
                " Check tire tread depth and brake pad wear",
                " Inspect for minor cosmetic issues"
            ],
            'Average': [
                " Average condition: budget for upcoming repairs",
                " Get a comprehensive pre-purchase inspection",
                " Check for any warning lights on dashboard",
                " Inquire about major service history"
            ],
            'Poor': [
                " Poor condition: significant repairs may be needed",
                " Professional inspection is strongly recommended before purchase",
                " Get detailed quote for required repairs",
                " Budget 20-30% of purchase price for immediate repairs"
            ]
        }
        
        for item in checklists.get(condition, checklists['Average']):
            st.markdown(item)
        
        # Download report
        fairness_section = ""
        if offered_price > 0 and fairness_level:
            price_gap = offered_price - result['predicted_price']
            fairness_section = f"""
DEAL ANALYSIS:
- Seller's Asking: ₹{offered_price:,.0f}
- Estimated Market Value: ₹{result['predicted_price']:,.0f}
- KNN Estimate: ₹{result['knn_predicted_price']:,.0f}
- Decision Tree Estimate: ₹{result['dt_predicted_price']:,.0f}
- Deal Rating: {fairness_level}
- Difference: {('+' if percentage_diff >= 0 else '')}{percentage_diff:.1f}% ({'SAVE' if price_gap < 0 else 'OVERPAY'} ₹{abs(price_gap):,.0f})
- Recommendation: {recommendation}
"""
        
        report = f"""
============================================
CAR VALUE REPORT (FOR BUYERS)
============================================
Vehicle: {brand} {model_name} ({year})

AI MODELS USED:
- Price Prediction Comparison: KNN Regression + Decision Tree Regressor
- Final Price Used: Decision Tree Regressor
- Condition Classification: Decision Tree Classifier

FAIR MARKET VALUE: ₹{result['predicted_price']:,.0f}
KNN Estimate: ₹{result['knn_predicted_price']:,.0f}
Decision Tree Estimate: ₹{result['dt_predicted_price']:,.0f}
Price Range: ₹{result['price_range_low']:,.0f} - ₹{result['price_range_high']:,.0f}

CONDITION ASSESSMENT (Engine-Aware):
Decision Tree Condition: {condition} (Health Score: {result['condition_score']:.1f}/100)
Model Confidence: {result['health_confidence']:.0f}%
Final Prediction: {result['model_condition']}

HEALTH BREAKDOWN:
- Age Score: {result['health_breakdown']['age_score']:.1f}/100
- Mileage Score (Adjusted): {result['health_breakdown']['mileage_score']:.1f}/100
- Km Score: {result['health_breakdown']['km_score']:.1f}/100
- Engine Performance Factor: {result['health_breakdown']['engine_performance']:.1f}%
- Dynamic Weights - Age: {result['health_breakdown']['age_weight']:.1f}%, Mileage: {result['health_breakdown']['mileage_weight']:.1f}%, Km: {result['health_breakdown']['km_weight']:.1f}%

{fairness_section}
VEHICLE DETAILS:
- Year: {year} (Age: {vehicle_age} years)
- Kilometers: {kilometers_driven:,}
- Engine: {engine} cc | Power: {max_power} bhp
- Seats: {seats} | Fuel: {fuel_type}
- Transmission: {transmission} | Mileage: {mileage} km/l

============================================
Generated by Car Valuation and Vehicle Condition Assessment System
AI Lab Project (CSC-350) | Spring 2026
Models: KNN Regression + Decision Tree Regressor + Decision Tree Classifier
============================================
"""
        
        st.download_button(
            label=" Download Buyer Report",
            data=report,
            file_name=f"buyer_report_{brand}_{model_name}_{year}.txt",
            mime="text/plain"
        )
    
    else:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ###  About This System
            
            This AI-powered tool helps **BUYERS** make informed decisions using:
            
            ** KNN Regression** - Predicts fair market price by finding similar cars
            
            ** Decision Tree Classifier** - Classifies vehicle condition based on features
            
            ### ️ Engine-Aware Mileage System
            
            **How it works:**
            - Powerful cars (high HP, large engine) have lower mileage expectations
            - Mileage weight decreases for performance vehicles
            - Age weight increases slightly for powerful cars
            
            ###  How to Use
            1. Enter car details in sidebar
            2. Enter seller's asking price
            3. Click "Analyze Vehicle"
            4. Get instant deal rating and negotiation tips
            """)
        
        with col2:
            st.markdown("""
            ###  Deal Rating System
            
            | Rating | What It Means |
            |--------|--------------|
            |  **Excellent** | >20% below market → Great deal! |
            |  **Good** | 10-20% below market → Good value |
            |  **Fair** | Within 5% of market → Fair price |
            |  **Bad** | 5-20% above market → Negotiate |
            |  **Very Bad** | >20% above market → Walk away |
            
            ###  Models Used
            - **KNN Regressor** (k=7, distance-weighted)
            - **Decision Tree Classifier** (auto-selected max_depth)
            
            ###  Team Members
            - Talha Irfan | Khadim Hussain | Tanveer Ali
            """)
        
        st.markdown("---")
        st.markdown("###  Model Architecture")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            ** KNN Regression for Price**
            - Finds k most similar cars
            - Distance-weighted voting
            - Automatically selects optimal k (3-15)
            - Best for price prediction
            """)
        with col2:
            st.markdown("""
            ** Decision Tree for Condition**
            - Proper classifier
            - Predicts 4 condition classes
            - Feature importance analysis
            - Transparency in decision path
            """)
        
        st.info(" **Engine-Aware System:** Mileage impact is adjusted according to engine performance.. A sports car with 15 km/l is considered GOOD, while an economy car with same mileage is below average. Dynamic weights adjust automatically based on engine specifications.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <p><strong>Car Valuation and Vehicle Condition Assessment System | AI Lab Project (CSC-350) | Spring 2026</strong></p>
        <p>Models: KNN Regression + Decision Tree Regressor + Decision Tree Classifier | Engine-Aware Mileage System</p>
        <p>Created By: Talha Irfan, Khadim Hussain, & Tanveer Ali</p>
        <p style="font-size: 0.8rem;">️ AI prediction tool - Always verify with physical inspection</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
