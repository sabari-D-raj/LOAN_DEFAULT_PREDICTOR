import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,mean_squared_error
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
class LoanDefault:
    def dataPRocess(self):
        df1=pd.read_csv("data/accepted_2007_to_2018Q4.csv",low_memory=False)
        df2=pd.read_csv("data/rejected_2007_to_2018Q4.csv",low_memory=False)
        self.data_ac=df1.copy().loc[:,'loan_amnt':'pymnt_plan']
        self.data_rj=df2.copy()
        #print(self.data_ac.isnull().sum())
        #print("\nrejected\n")
        #print(self.data_rj.isnull().sum())
        self.data_ac.info()
        print("rejected")
        self.data_rj.info()
        nums_col_ac=self.data_ac.select_dtypes(include=np.number).columns
        nums_col_rj=self.data_rj.select_dtypes(include=np.number).columns
        cat_col_ac=self.data_ac.select_dtypes(include=['object','str']).columns
        cat_col_rj=self.data_rj.select_dtypes(include=['object','str']).columns
        self.data_ac[nums_col_ac]=self.data_ac[nums_col_ac].fillna(self.data_ac[nums_col_ac].median())
        self.data_rj[nums_col_rj]=self.data_rj[nums_col_rj].fillna(self.data_rj[nums_col_rj].median())
        self.data_ac[cat_col_ac]=self.data_ac[cat_col_ac].fillna('UNKNOWN')
        self.data_rj[cat_col_rj]=self.data_rj[cat_col_rj].fillna('UNKNOWN')
        print(self.data_ac.isnull().sum())
        print(self.data_rj.isnull().sum())
        print(self.data_ac['loan_status'].value_counts())
        print(self.data_ac['grade'].value_counts())
        print(self.data_ac['emp_length'].value_counts())
        status_map={
            "Fully Paid":0,
             "Charged Off":1,
             "Default":1,
             "Does not meet the credit policy. Status:Fully Paid":0,
             "Does not meet the credit policy. Status:Charged Off":1 
        }
        self.data_ac['loan_status']=self.data_ac['loan_status'].map(status_map)
        print("loan status")
        self.data_ac.dropna(subset=['loan_status'],inplace=True)
        self.data_ac['loan_status'] = self.data_ac['loan_status'].astype(int)
        self.encoders = {}
        cat_col_ac = self.data_ac.drop(columns=['loan_status']).select_dtypes(include=['object', 'str']).columns
        for col in cat_col_ac:
            le = LabelEncoder()
        self.data_ac[col] = le.fit_transform(self.data_ac[col].astype(str))
        self.encoders[col] = le
        self.x=self.data_ac.drop(columns=['loan_status'])
        self.y=self.data_ac['loan_status']
        return self.x,self.y
    def Model_Training():
        pass
a=LoanDefault()
a.dataPRocess()