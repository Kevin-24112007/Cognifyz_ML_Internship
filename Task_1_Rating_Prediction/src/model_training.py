from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

def create_preprocessor():

    numerical_features = [
        "Average Cost for two",
        "Price range",
        "Votes"
    ]
    categorical_features = [
        "Country Code",
        "City",
        "Cuisines",
        "Has Table booking",
        "Has Online delivery"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    return preprocessor


def train_models(X, y, random_state=50):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state
    )

    linear_preprocessor = create_preprocessor()
    tree_preprocessor = create_preprocessor()

    #linear Regression pipeline
    linear_model = Pipeline(steps=[
        ("preprocessor", linear_preprocessor),
        ("regressor", LinearRegression())
    ])

    #decision tree pipeline
    tree_model = Pipeline(steps=[
        ("preprocessor", tree_preprocessor),
        ("regressor", DecisionTreeRegressor(
            max_depth=15,
            random_state=random_state
        ))
    ])

    linear_model.fit(X_train, y_train)
    tree_model.fit(X_train, y_train)

    print("Both regression models trained successfully")

    return (
        linear_model,
        tree_model,
        X_train,
        X_test,
        y_train,
        y_test
    )