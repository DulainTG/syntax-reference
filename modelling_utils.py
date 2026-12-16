# baseline OLS - all features no additional 

from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer





def linear(X_train, model):

    cat_transformer = make_pipeline(
        SimpleImputer( missing_values=np.nan, strategy="constant", fill_value="missing"),
        OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20
)
    )


    num_transformer = make_pipeline(
        
        SimpleImputer(missing_values= np.nan, strategy="median"),
        StandardScaler()
    )

   

    num_cols_train = X_train.select_dtypes(include = "number").columns
    cat_cols_train =  X_train.select_dtypes(include = "object").columns

    



    preprocessor = ColumnTransformer([
        ("num", num_transformer, num_cols_train),
        ("cat", cat_transformer, cat_cols_train),
    

    ])


    pipeline = make_pipeline(
        preprocessor, 
        model
    )
    return pipeline



def evaluate(model, X, y):
    y_preds = model.predict(X)

    print("r2:", r2_score(y, y_preds))
    print("rmse:", root_mean_squared_error(y, y_preds))
    print("mae:", mean_absolute_error(y, y_preds))

    residuals = y - y_preds

    return residuals, y_preds
                            

    
