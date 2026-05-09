# Health Insurance Cross-Sell — Project Notebook
> **Source**: `2.0.aab_health_insurance_cross_sell.ipynb`  
> **Purpose**: Classification / Learning-to-Rank model that predicts the purchase propensity of existing health-insurance customers for a vehicle-insurance cross-sell offer.

---

# Imports

```python
import pandas                 as pd
import numpy                  as np

import seaborn                as sns
import scikitplot             as skplt #pip install scikit-plot 

from   matplotlib             import pyplot as plt
from   matplotlib             import pylab
from   pylab                  import *
import missingno                                   as msno
from boruta               import BorutaPy

from   sklearn                import preprocessing as pp
from   sklearn                import model_selection as ms
from   sklearn                import ensemble as en
from   sklearn                import neighbors as nh
from   sklearn                import linear_model    as lm
from   sklearn.ensemble       import RandomForestClassifier
import pickle                 as pkl
from   flask                  import Flask, request, Response
import requests
import json
import os
from   IPython.display        import Image
import scipy.stats            as ss
import psycopg2
import warnings

warnings.filterwarnings("ignore")

%matplotlib inline
from IPython.core.display  import HTML
```

## Helper Functions

```python
def create_connection_database(host_name, port_num, database_name, user_name, password_name):
    connection = None
    connection = psycopg2.connect(
                        host = host_name,
                        port = port_num,
                        database = database_name,
                        user = user_name,
                        password = password_name)
    return connection

def cramer_v(x,y):
    cm = pd.crosstab(x,y).values
    n = cm.sum()
    r,k = cm.shape
    
    chi2 = ss.chi2_contingency(cm)[0]
    chi2corr = max(0,chi2 - (k-1)*(r-1)/(n-1))
    
    kcorr=k - (k-1)**2/(n-1) 
    rcorr=r - (r-1)**2/(n-1) 
    
    v = np.sqrt( (chi2corr/n) / (min (kcorr-1,rcorr-1)))
    return v   

def corr_cramer_v(categorical_attributes):
    cat_attributes_list = categorical_attributes.columns.tolist()

    corr_dict={}

    for i in range(len(cat_attributes_list)):
        corr_list=[]
        for j in range(len(cat_attributes_list)):
            ref=cat_attributes_list[i]
            feat=cat_attributes_list[j]
            corr = cramer_v(categorical_attributes[ref],categorical_attributes[feat])
            corr_list.append(corr)
        corr_dict[ref]= corr_list
    return corr_dict

def precision_at_k( data, k=2000 ):
    # reset index
    data = data.reset_index( drop=True )

    # create ranking order
    data['ranking'] = data.index + 1 

    data['precision_at_k'] = data['response'].cumsum() / data['ranking']

    return data.loc[k, 'precision_at_k']

def recall_at_k( data, k=2000 ):
    # reset index
    data = data.reset_index( drop=True )

    # create ranking order
    data['ranking'] = data.index + 1 

    data['recall_at_k'] = data['response'].cumsum() / data['response'].sum()

    return data.loc[k, 'recall_at_k']


def jupyter_settings():
    %matplotlib inline
    %pylab inline
    
    plt.style.use('fivethirtyeight')
    plt.rcParams['figure.figsize'] = [20, 8]
    plt.rcParams['font.size'] = 24
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = 'Ubuntu'
    plt.rcParams['font.monospace'] = 'Ubuntu Mono'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titlesize'] = 15
    plt.rcParams['xtick.labelsize'] = 6
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 12
    plt.rcParams['figure.titlesize'] = 12
    
    display( HTML( '<style>.container { width:70% !important; }</style>') )
    pd.options.display.max_columns = None
    pd.options.display.max_rows = None
    pd.set_option( 'display.expand_frame_repr', False )
    
    #sns.set()
    sns.set_style('ticks')
    
# Supress Scientific Notation
np.set_printoptions(suppress=True)
pd.set_option('display.float_format', '{:.2f}'.format)
```

```python
jupyter_settings()
```

# Loading Dataset

```python
# #connect to the DB
# host_name     = "comunidade-ds-postgres.c50pcakiuwi3.us-east-1.rds.amazonaws.com"
# port_num      = 5432 
# database_name = "comunidadedsdb"
# user_name     = "member"
# password_name = "xxxxxxx"

# #make connection with DB
# conn = create_connection_database (host_name, port_num, database_name, user_name, password_name)

# #checking tables in schema
# cur = conn.cursor()

# cur.execute("""SELECT table_schema, table_name
#                       FROM information_schema.tables
#                       WHERE table_schema != 'pg_catalog'
#                       AND table_schema != 'information_schema'
#                       AND table_type='BASE TABLE'
#                       ORDER BY table_schema, table_name""")

# schemas_db = cur.fetchall()

# # cursor close
# cur.close()

# df_insurance = sqlio.read_sql_query("Select * from pa004.insurance", conn)
# df_vehicle = sqlio.read_sql_query("Select * from pa004.vehicle", conn)
# df_users = sqlio.read_sql_query("Select * from pa004.users", conn)

# #close the connection
# conn.close()

# #checking each shape of dataframes
# print('Tables shape:\n Insurance: {}\n Vehicle: {}\n Users: {}'.format(df_insurance.shape,df_vehicle.shape, df_users.shape ))
```

```python
# df0 = df_users.merge(df_vehicle, how = 'outer', on='id')
# df0 = df0.merge(df_insurance, how = 'outer', on='id')

# #cleaning memory of dataframes used to collect data from DB
# df_vehicle = None
# df_users = None
# df_insurance = None

# df0.sample(5)
```

```python
df_raw = pd.read_csv('../health_insurance_cross_sell/data/raw/train.csv')
print('Number of Rows df_raw: {}'.format(df_raw.shape[0]))
```

```python
df_raw.head()
```

## Separating  test data

```python
X_test = df_raw.drop(['Response'], axis = 1)
y_test = df_raw['Response'].copy()

df0, X_test, y0, y_test = ms.train_test_split(X_test,y_test,test_size=0.1)

df0 = pd.concat([df0, y0], axis = 1)
```

```python
df_test = X_test
df_test.to_csv('data/raw/df_test.csv')
```

# Data Description

```python
df1 = df0.copy()
```

## Data Dimension

```python
print( 'Number of Rows: {}'.format( df1.shape[0] ) )
print( 'Number of Columns: {}'.format( df1.shape[1] ) )
```

## Rename Columns

```python
df1.columns = map(str.lower, df1.columns)
```

## Data Types

```python
df1.info()
```

### Columns Description

- **Id**: Customer identifier 
- **Gender**: Gender of customer
- **Age**: Age of customer
- **Driving License**: 0 if customer does not have the permission for drive; 1 if customer has the permission for drive
- **Region Code**: Region code of customer
- **Previously Insured**: 0 if customer does not have a vehicle insurance; 1 if customer already has a vehicle insurance.
- **Vehicle Age**: Age of vehicle
- **Vehicle Damage**: 0 if customer never got involved in a previous vehicle damage; 1 if customer already had a vehicle damage
- **Annual Premium**: amount paid for health insurance to the company anualy.
- **Policy sales channel**: anonymous code for contact with customer.
- **Vintage**: time (in days) that customer bought his health assurance.
- **Response**: 0 if customer has no interest in product; 1 if customer has interest in product

## Check NA

```python
aux=df1.isna().sum().sort_values(ascending=False)
aux1=df1.isna().sum().sort_values(ascending=False)/df1.shape[0]*100

NaN=pd.concat([aux,aux1],axis=1)
NaN.columns=['NaN', 'NaN %']
NaN
```

```python
%matplotlib inline
msno.matrix(df1);
```

## Data Descriptive

```python
num_attributes = df1[['age', 'annual_premium', 'vintage']]

cat_attributes = df1[['driving_license', 'previously_insured', 'vehicle_damage', 'vehicle_age', 'gender', 'region_code', 'policy_sales_channel' ]]

target_atribute = df1['response']
```

### Numerical Attributes

```python
# central tendency - mean, median
ct1 = pd.DataFrame( num_attributes.apply( np.mean ) ).T
ct2 = pd.DataFrame( num_attributes.apply( np.median ) ).T

# dispersion - std, min, max, range, skew, kurtosis
d1 = pd.DataFrame( num_attributes.apply( np.std ) ).T 
d2 = pd.DataFrame( num_attributes.apply( min ) ).T 
d3 = pd.DataFrame( num_attributes.apply( max ) ).T 
d4 = pd.DataFrame( num_attributes.apply( lambda x: x.max() - x.min() ) ).T 
d5 = pd.DataFrame( num_attributes.apply( lambda x: x.skew() ) ).T 
d6 = pd.DataFrame( num_attributes.apply( lambda x: x.kurtosis() ) ).T 

# concatenate
m = pd.concat( [d2, d3, d4, ct1, ct2, d1, d5, d6] ).T.reset_index()
m.columns = ['attributes', 'min', 'max', 'range', 'mean', 'median', 'std', 'skew', 'kurtosis']
m
```

```python
fig, axs = plt.subplots(3, figsize = (6,8))
sns.distplot(df1['age'], ax=axs[0], bins = 6)
sns.distplot(df1['annual_premium'], ax=axs[1])
sns.distplot(df1['vintage'], ax=axs[2]);
```

### Categorical Attributes

```python
cat_attributes.apply(lambda x: x.unique().shape[0])
```

```python
fig, axs = plt.subplots(ncols = 3, nrows = 2,  figsize = (20,12))
sns.countplot( df1['driving_license'],ax=axs[0][0])
sns.countplot( df1['previously_insured'],ax=axs[0][1] )
sns.countplot( df1['vehicle_damage'],ax=axs[0][2] )
sns.countplot( df1['vehicle_age'],ax=axs[1][0] )
sns.countplot( df1['gender'],ax=axs[1][1] )
sns.countplot( df1['region_code'],ax=axs[1][2] )
```

### Target

```python
df1['response'].value_counts()
```

```python
sns.countplot( df1['response'])
```

## Hypothesis

- People is equaly interested in insurance regardless their gender
**FALSE**
- The older the vehicle the greater is the interest in acquiring an insurance
**TRUE**
- If the owner damaged his vehicle before, he is more likely to acquire an insurance
**TRUE**
- People who has driving license are more interested in insurance
**FALSE**
- Different regions have different interesst in insurance
**TRUE**
- Different policy sales channel have different outcome for the customer
**TRUE**
- Who was previosly insured is less likely to acquire a new insurance service (had already showed commitment)
**TRUE**
- The higher Annual Premium, the lower interest in insurance
**FALSE**
- The higher vintage, the higher interest in insurance
**FALSE**
- The higher age, the higher interest in insurance
**TRUE**

# Feature Engineering

```python
df2 =  df1.copy()
```

```python
# vehicle age
df2['vehicle_age'] =  df2['vehicle_age'].apply( lambda x: 'over_2_years' if x == '> 2 Years' else 'between_1_2_year' if x == '1-2 Year' else 'below_1_year' ) 

# vehicle damage
df2['vehicle_damage'] =  df2['vehicle_damage'].apply( lambda x: 1 if x == 'Yes' else 0 )
```

# EDA

```python
df3 = df2.copy()
```

```python
aux1 = df3[df3['response'] == 1]
aux2 = df3[df3['response'] == 0]
```

## People is equaly interested in insurance regardless their gender

```python
aux10=pd.crosstab(df3['gender'], df3['response'])
aux10['percent'] = aux10[1]/(aux10[1]+aux10[0])
aux10
```

## The older the vehicle the greater is the interest in acquiring an insurance

```python
x = aux1['age'].mean()
y = aux2['age'].mean()

print('age of interested     (mean):', x)
print('age of not interested (mean):', y)
```

```python
#'age'
sns.boxplot( x='response', y='age', data=df3 )
```

```python
aux00 = df3.loc[df3['response'] == 0, 'age']
sns.histplot( aux00 );
```

```python
aux00 = df3.loc[df3['response'] == 1, 'age']
sns.histplot( aux00 );
```

## The older vehicle the greater is the interest in acquiring an insurance

```python
#'vehicle_age'
df3[['vehicle_age', 'response']].value_counts( normalize=True ).reset_index()
```

```python
aux9=pd.crosstab(df3['vehicle_age'], df3['response'])
aux9['percent'] = aux9[1]/(aux9[1]+aux9[0])
aux9
```

```python
aux = df3[['vehicle_age', 'response']].groupby( 'response' ).count().reset_index()
aux['vehicle_age_perc'] = aux['vehicle_age'] / aux['vehicle_age'].sum()
sns.barplot( x='response', y='vehicle_age', data=aux );
aux.head()
```

## If the owner *damaged* his vehicle before, he is more likely to acquire an insurance

```python
#'vehicle_damage'
aux = df3[['vehicle_damage', 'response']].groupby( 'response' ).sum().reset_index()
aux.head()
aux['vehicle_damage_perc'] = aux['vehicle_damage'] / aux['vehicle_damage'].sum()
sns.barplot( x='response', y='vehicle_damage', data=aux );
aux.head()
```

## People who has driving license are more interested in insurance

```python
#'driving_license'
aux = df3[['driving_license', 'response']].groupby( 'response' ).sum().reset_index()
aux.head()
aux['driving_license_perc'] = aux['driving_license'] / aux['driving_license'].sum()
sns.barplot( x='response', y='driving_license', data=aux )
aux.head
```

## Different regions have different interesst in insurance

```python
# 'region_code'
aux0 = df3[['id', 'region_code', 'response']].groupby( ['region_code', 'response'] ).count().reset_index()

sns.scatterplot( x='region_code', y='id', hue='response', data=aux0 );
```

## Different policy sales channel have different outcome for the customer

```python
#'policy_sales_channel'
plt.figure( figsize=(24, 12 ))
aux = df3[['policy_sales_channel', 'response']].groupby( 'policy_sales_channel').sum().reset_index()
sns.barplot( x='response', y='policy_sales_channel', data=aux );
```

## Who was previosly insured is less likely to acquire a new insurance service (had already showed commitment)

```python
#'previously_insured'
pd.crosstab( df3['previously_insured'], df3['response'] ).apply( lambda x: x / x.sum(), axis=1 )
```

## The higher Annual Premium, the lower interest in insurance

```python
#'annual_premium'
sns.boxplot( x='response', y='annual_premium', data=df3 )
```

```python
#'annual_premium'
aux = df3[df3['annual_premium'] < 100000]
sns.boxplot( x='response', y='annual_premium', data=aux )
```

```python
aux1 = df3[df3['response'] == 1]
aux2 = df3[df3['response'] == 0]

x = aux1['annual_premium'].mean()
y = aux2['annual_premium'].mean()

print('Annual premium interested     (mean):', x)
print('Annual premium not interested (mean):', y)
```

```python
aux3 = df3[df3['annual_premium'] > 3000]

sns.histplot(aux3, x="annual_premium", hue="response", kde = True)
sns.despine(offset = 10, trim = True);
```

## The higher vintage, the higher interest in insurance

```python
aux00 = df3.loc[df3['response'] == 1, 'vintage']
sns.histplot( aux00 )
```

```python
aux00 = df3.loc[df3['response'] == 0, 'vintage']
sns.histplot( aux00 )
```

```python
x = aux1['vintage'].mean()
y = aux2['vintage'].mean()

print('vintage of interested     (mean):', x)
print('vintage of not interested (mean):', y)
```

```python
sns.boxplot(x = 'response', y = 'vintage', data = df3)
sns.despine(offset = 10, trim = True);
```

## The higher age, the higher interest in insurance

```python
x = aux1['age'].mean()
y = aux2['age'].mean()

print('age of interested     (mean):', x)
print('age of not interested (mean):', y)
```

```python
sns.boxplot(x = 'response', y = 'age', data = df3);
sns.despine(offset = 10, trim = True)
```

## Multivariable Analysis

### Numerical Attributes

```python
fig = plt.subplots(figsize = (12,8))
correlation = num_attributes.corr(method = 'pearson')
sns.heatmap(correlation, annot = True);
```

### Categorical Attributes

```python
fig = plt.subplots(figsize = (12,8))
sns.heatmap(pd.DataFrame(corr_cramer_v(cat_attributes)), annot=True);
```

# Data Preparation

```python
df4=df3.copy()
```

```python
df4.columns
```

```python
df4.head()
```

## Standardization

```python
ss = pp.StandardScaler()

# annual_premium
df4['annual_premium'] = ss.fit_transform( df4[['annual_premium']].values )
pkl.dump( ss, open('../health_insurance_cross_sell/src/features/annual_premium_scaler.pkl', 'wb' ) )
```

## Rescaling

```python
mms_age = pp.MinMaxScaler()
mms_vintage = pp.MinMaxScaler()

# Age
df4['age'] = mms_age.fit_transform( df4[['age']].values )
pkl.dump( mms_age, open( '../health_insurance_cross_sell/src/features/age_scaler.pkl', 'wb' ) )
# vintage
df4['vintage'] = mms_vintage.fit_transform( df4[['vintage']].values )
pkl.dump( mms_vintage, open( '../health_insurance_cross_sell/src/features/vintage_scaler.pkl', 'wb' ) )
```

## Encoder

```python
# gender - One Hot Encoding / Target Encoding
target_encode_gender = df4.groupby('gender')['response'].mean()
df4.loc[:,'gender'] = df4['gender'].map(target_encode_gender)
pkl.dump( target_encode_gender, open('../health_insurance_cross_sell/src/features/target_encode_gender_scaler.pkl', 'wb' ) )

# region_code - Target Encoding / Frequency Encoding
df4['region_code'] = df4['region_code'].astype(np.int64)
target_encode_region_code = df4.groupby( 'region_code' )['response'].mean()
df4.loc[:, 'region_code'] = df4['region_code'].map( target_encode_region_code )
pkl.dump( target_encode_region_code, open( '../health_insurance_cross_sell/src/features/target_encode_region_code_scaler.pkl', 'wb' ) )

# vehicle_age - One Hot Encoding / Frequency Encoding
df4 = pd.get_dummies( df4, prefix='vehicle_age', columns=['vehicle_age'] )

# policy_sales_channel - Target Encoding / Frequency Encoding
df1['policy_sales_channel'] = df1['policy_sales_channel'].astype(np.int64)
fe_policy_sales_channel = df4.groupby( 'policy_sales_channel' ).size() / len( df4 ) 
df4.loc[:, 'policy_sales_channel'] = df4['policy_sales_channel'].map( fe_policy_sales_channel )
pkl.dump( fe_policy_sales_channel, open( '../health_insurance_cross_sell/src/features/fe_policy_sales_channel_scaler.pkl', 'wb' ) )
```

## Train preparation

```python
X = df4.drop( 'response', axis=1 )
y = df4['response'].copy() 

x_train, x_validation, y_train, y_validation = ms.train_test_split( X, y, test_size=0.20 )

df4 = pd.concat( [x_train, y_train], axis=1 )
```

# Feature Selection

```python
df5=df4.copy()
```

## Features Importancia

```python
# model definition
forest = en.ExtraTreesClassifier( n_estimators=250, random_state=0, n_jobs=-1 )

# data preparation
x_train_n = df5.drop( ['id', 'response'], axis=1 )
y_train_n = y_train.values
forest.fit( x_train_n, y_train_n )
```

```python
importances = forest.feature_importances_
std = np.std([tree.feature_importances_ for tree in forest.estimators_], axis=0)
indices = np.argsort(importances)[::-1]

# Print the feature ranking
print("Feature ranking:")
df = pd.DataFrame()
for i, j in zip( x_train_n, forest.feature_importances_ ):
    aux = pd.DataFrame( {'feature': i, 'importance': j}, index=[0] )
    df = pd.concat( [df, aux], axis=0 )
    
print( df.sort_values( 'importance', ascending=False ) )

# Plot the impurity-based feature importances of the forest
plt.figure()
plt.title("Feature importances")
plt.bar(range(x_train_n.shape[1]), importances[indices], color="r", yerr=std[indices], align="center")
plt.xticks(range(x_train_n.shape[1]), indices)
plt.xlim([-1, x_train_n.shape[1]])
plt.show()
```

## Boruta

```python
x_train_b = x_train.values
y_train_b = y_train.values.ravel()

rf = RandomForestClassifier( n_jobs=-1)
boruta = BorutaPy(rf,n_estimators='auto',verbose=0,random_state=32).fit(x_train_b,y_train_b)
```

```python
#comentado para não fazer o algoritimo do boruta#
cols_selected = boruta.support_.tolist()

#colunas selecionadas
x_train_fs=x_train
cols_selected_boruta = x_train_fs.iloc[:,cols_selected].columns.to_list()

#colunas não selecionadas
cols_not_selected_boruta = list(np.setdiff1d(x_train_fs.columns,cols_selected_boruta))
print("BorutaSelected Column:")
cols_selected_boruta
```

# Machine Learning

```python
cols_selected = ['annual_premium', 'vintage', 'age', 'region_code', 'previously_insured',
                 'policy_sales_channel','vehicle_damage']

x_train = df5[cols_selected]
x_val = x_validation[cols_selected]
y_val = y_validation.copy()
```

## Logistic Regression

```python
# model definition
lr_model = lm.LogisticRegression( random_state=42 ) 

# model training
lr_model.fit( x_train, y_train )

# model prediction
yhat_lr = lr_model.predict_proba( x_val )
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_lr );
```

```python
#Scikitplot library is there to help
skplt.metrics.plot_lift_curve( y_val, yhat_lr );
```

## KNN

```python
# model definition
knn_model = nh.KNeighborsClassifier( n_neighbors=7 )

# model training
knn_model.fit( x_train, y_train )

# model prediction - Poder de GENERALIZACAO 
yhat_knn = knn_model.predict_proba( x_val )
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_knn );
```

```python
#Scikitplot library is there to help
skplt.metrics.plot_lift_curve( y_val, yhat_knn );
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_lr );
```

## Extra Trees

```python
# model definition
et = en.ExtraTreesClassifier( n_estimators=1000, n_jobs=-1, random_state=42 )

# model fit
et.fit( x_train, y_train )

# model predict
yhat_et = et.predict_proba( x_val )
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_et);
```

```python
#Scikitplot library is there to help
skplt.metrics.plot_lift_curve( y_val, yhat_et );
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_lr );
```

## Random Forest

```python
RandomForestClassifier().get_params()
```

```python
# model definition
rf = en.RandomForestClassifier( n_estimators=1000, n_jobs=None, random_state=42 ) 

# model training
rf.fit( x_train, y_train )

# model prediction
yhat_rf = rf.predict_proba( x_val )
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_rf );
```

```python
#Scikitplot library is there to help
skplt.metrics.plot_lift_curve( y_val, yhat_rf );
```

```python
# Accumulative Gain
skplt.metrics.plot_cumulative_gain( y_val, yhat_lr );
```

# Model Performance

## Logistic Regression

```python
# copy data
df8 = x_validation.copy()
df8['response'] = y_validation.copy()

# propensity score
df8['score'] = yhat_lr[:, 1].tolist()

# sorte clients by propensity score
df8 = df8.sort_values( 'score', ascending=False )

# compute precision at k
precision_at_50 = precision_at_k( df8, k=50 )
print( 'Precision at K: {}'.format( precision_at_50 ) )

# compute precision at k
precision_at_50 = recall_at_k( df8, k=50 )
print( 'Recall at K: {}'.format( precision_at_50 ) )
```

## KNN

```python
# copy data
df8 = x_validation.copy()
df8['response'] = y_validation.copy()

# propensity score
df8['score'] = yhat_knn[:, 1].tolist()

# sorte clients by propensity score
df8 = df8.sort_values( 'score', ascending=False )

# compute precision at k
precision_at_50 = precision_at_k( df8, k=50 )
print( 'Precision at K: {}'.format( precision_at_50 ) )

# compute precision at k
precision_at_50 = recall_at_k( df8, k=50 )
print( 'Recall at K: {}'.format( precision_at_50 ) )
```

## Extra Trees

```python
# copy data
df8 = x_validation.copy()
df8['response'] = y_validation.copy()

# propensity score
df8['score'] = yhat_et[:, 1].tolist()

# sorte clients by propensity score
df8 = df8.sort_values( 'score', ascending=False )

# compute precision at k
precision_at_50 = precision_at_k( df8, k=50 )
print( 'Precision at K: {}'.format( precision_at_50 ) )

# compute precision at k
precision_at_50 = recall_at_k( df8, k=50 )
print( 'Recall at K: {}'.format( precision_at_50 ) )
```

## Random Forest

```python
# copy data
df8 = x_validation.copy()
df8['response'] = y_validation.copy()

# propensity score
df8['score'] = yhat_rf[:, 1].tolist()

# sorte clients by propensity score
df8 = df8.sort_values( 'score', ascending=False )

# compute precision at k
precision_at_50 = precision_at_k( df8, k=50 )
print( 'Precision at K: {}'.format( precision_at_50 ) )

# compute precision at k
precision_at_50 = recall_at_k( df8, k=50 )
print( 'Recall at K: {}'.format( precision_at_50 ) )
```

# Deploy to Production

```python
# Save trained model
pkl.dump( lr_model, open('../health_insurance_cross_sell/src/models/model_linear_regression.pkl', 'wb' ))
```

```python
import pickle as pkl
import numpy as np
import pandas as pd


class HealthInsurance( object ):
    
        
    def __init__( self ):
        self.home_path = '/home/alessandra/Repos/health_insurance_cross_sell/health_insurance/'
        self.annual_premium_scaler =            pkl.load( open( self.home_path + 'src/features/annual_premium_scaler.pkl', 'rb' ) )
        self.age_scaler =                       pkl.load( open( self.home_path + 'src/features/age_scaler.pkl', 'rb' ) ) 
        self.vintage_scaler =                   pkl.load( open( self.home_path + 'src/features/vintage_scaler.pkl', 'rb' ) ) 
        self.target_encode_gender_scaler =      pkl.load( open( self.home_path + 'src/features/target_encode_gender_scaler.pkl', 'rb' ) )
        self.target_encode_region_code_scaler = pkl.load( open( self.home_path + 'src/features/target_encode_region_code_scaler.pkl', 'rb' ) )
        self.fe_policy_sales_channel_scaler =   pkl.load( open( self.home_path + 'src/features/fe_policy_sales_channel_scaler.pkl', 'rb' ) )
        
    def data_cleaning( self, df1 ):
        # 1.1. Rename Columns
        cols_new = ['id', 'gender', 'age', 'driving_license', 'region_code', 'previously_insured', 'vehicle_age', 
                    'vehicle_damage', 'annual_premium', 'policy_sales_channel', 'vintage']

        # rename 
        df1.columns = cols_new
        
        df1['region_code'] = df1['region_code'].astype(np.int64)
        df1['policy_sales_channel'] = df1['policy_sales_channel'].astype(np.int64)
        
        return df1 

    
    def feature_engineering( self, df2 ):
        # 2.0. Feature Engineering

        # Vehicle Damage Number
        df2['vehicle_damage'] = df2['vehicle_damage'].apply( lambda x: 1 if x == 'Yes' else 0 )

        # Vehicle Age
        df2['vehicle_age'] =  df2['vehicle_age'].apply( lambda x: 'over_2_years' if x == '> 2 Years' else 'between_1_2_year' if x == '1-2 Year' else 'below_1_year' )
        
        return df2
    
    
    def data_preparation( self, df5 ):
        # anual premium - StandarScaler
        df5['annual_premium'] = self.annual_premium_scaler.transform( df5[['annual_premium']].values )

        # Age - MinMaxScaler
        df5['age'] = self.age_scaler.transform( df5[['age']].values )

        # Vintage - MinMaxScaler
        df5['vintage'] = self.vintage_scaler.transform( df5[['vintage']].values )

        # gender - One Hot Encoding / Target Encoding
        df5.loc[:, 'gender'] = df5['gender'].map( self.target_encode_gender_scaler )

        # region_code - Target Encoding / Frequency Encoding
        df5.loc[:, 'region_code'] = df5['region_code'].map( self.target_encode_region_code_scaler )

        # vehicle_age - One Hot Encoding / Frequency Encoding
        df5 = pd.get_dummies( df5, prefix='vehicle_age', columns=['vehicle_age'] )

        # policy_sales_channel - Target Encoding / Frequency Encoding
        df5.loc[:, 'policy_sales_channel'] = df5['policy_sales_channel'].map( self.fe_policy_sales_channel_scaler )
        
        # Feature Selection
        cols_selected = ['annual_premium', 'vintage', 'age', 'region_code', 'vehicle_damage', 'previously_insured',
                         'policy_sales_channel']
        
        return df5[ cols_selected ]
    
    
    def get_prediction( self, model, original_data, test_data ):
        # model prediction
        pred = model.predict_proba( test_data )

        # join prediction into original data
        original_data['score'] = pred[:, 1].tolist()
        
        return original_data.to_json( orient='records', date_format='iso' )
```

## API Handler

```python
# loading model

import pickle as pkl
import pandas as pd
from flask import Flask, request, Response
from healthinsurance.HealthInsurance import HealthInsurance

#path = ''
#model = pkl.load( open( path +'src/models/model_linear_regression.pkl', 'rb' ) )

path = '/home/alessandra/Repos/pa004_health_insurance_cross_sell/health_insurance/'
model = pkl.load( open( path + 'src/models/model_linear_regression.pkl', 'rb' ) )


# initialize API
app = Flask( __name__ )

@app.route( '/healthinsurance/predict', methods=['POST'] )
def healthinsurance_predict():
    test_json = request.get_json()

    if test_json: # there is data
        if isinstance( test_json, dict ): # unique example
            test_raw = pd.DataFrame( test_json, index=[0] )
            
        else: # multiple example
            test_raw = pd.DataFrame( test_json, columns=test_json[0].keys() )
            
        # Instantiate Rossmann class
        pipeline = HealthInsurance()
        
        # data cleaning
        df1 = pipeline.data_cleaning( test_raw )
        
        # feature engineering
        df2 = pipeline.feature_engineering( df1 )
        
        # data preparation
        df3 = pipeline.data_preparation( df2 )
        
        # prediction
        df_response = pipeline.get_prediction( model, test_raw, df3 )
        
        return df_response
    
    else:
        return Response( '{}', status=200, mimetype='application/json' )
    
if __name__ == '__main__':
    app.run( '0.0.0.0', debug=True )
```

##  API Tester

```python
# loading test dataset
df_test=df_test.sample(10)
df_test
```

```python
# df_test['Region_Code'] = df_test['Region_Code'].astype(np.int64)
# df_test['Policy_Sales_Channel'] = df_test['Policy_Sales_Channel'].astype(np.int64)
# df_test['Annual_Premium'] = df_test['Annual_Premium'].astype(np.int64)

# df_test.fillna(999, inplace=True)
```

```python
print( 'Number of Rows: {}'.format( df_test.shape[0] ) )
print( 'Number of Columns: {}'.format( df_test.shape[1] ) )
```

```python
# convert dataframe to json
data = json.dumps( df_test.to_dict( orient='records' ) )
```

```python
data
```

```python
# API Call
#url = 'http://0.0.0.0:5000/healthinsurance/predict'
url = 'https://health-insurance-ab.herokuapp.com/healthinsurance/predict'
header = {'Content-type': 'application/json' }

r = requests.post( url, data=data, headers=header )
print( 'Status Code {}'.format( r.status_code ) )
```

```python
d1 = pd.DataFrame( r.json(), columns=r.json()[0].keys() )
d1.sort_values( 'score', ascending=False ).head()
```

