import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,precision_score,mean_squared_error,f1_score,recall_score
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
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
        self.nums_col_ac=self.data_ac.select_dtypes(include=np.number).columns
        nums_col_rj=self.data_rj.select_dtypes(include=np.number).columns
        cat_col_ac=self.data_ac.select_dtypes(include=['object','str']).columns
        cat_col_rj=self.data_rj.select_dtypes(include=['object','str']).columns
        self.data_ac[self.nums_col_ac]=self.data_ac[self.nums_col_ac].fillna(self.data_ac[self.nums_col_ac].median())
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
        print("Before encoding:")
        print(self.data_ac['term'].value_counts().head(10))
        self.encoders = {}
        cat_col_ac = self.data_ac.drop(columns=['loan_status']).select_dtypes(include=['object', 'str']).columns
        for col in cat_col_ac:
            self.data_ac[col] = self.data_ac[col].astype(str).str.strip()
            le = LabelEncoder()
            self.data_ac[col] = le.fit_transform(self.data_ac[col].astype(str))
            self.encoders[col] = le
        
        self.scaler=StandardScaler()
        self.data_ac[self.nums_col_ac]=self.scaler.fit_transform(self.data_ac[self.nums_col_ac])
        self.x=self.data_ac.drop(columns=['loan_status'])
        self.y=self.data_ac['loan_status']
        return self.x,self.y
    def Model_Training(self):
        x,y=self.dataPRocess()
        xtrain,xtest,ytrain,ytest=train_test_split(x,y,test_size=0.2,random_state=42)
        configs={
            "logisticRegression":LogisticRegression(max_iter=3000),
            "xgboost":XGBClassifier(eval_metric='logloss',random_state=42)
        }
        self.histories={}
        self.models={}
        for name,model in configs.items():
            hist=model.fit(xtrain,ytrain)
            print(f"{name}model is trained")
            self.pred=model.predict(xtest)
            self.models[name]=model
            self.histories[name]=hist
            self.histories[name]={
                "Accuracy":accuracy_score(ytest,self.pred),
                "precsion":precision_score(ytest,self.pred),
                "meanSquared error":mean_squared_error(ytest,self.pred),
                "f1Score":f1_score(ytest,self.pred),
                "recallScore":recall_score(ytest,self.pred)
                
            }
            print("\n", name)
            print("Accuracy:", self.histories[name]["Accuracy"])
            print("Precision:", self.histories[name]["precsion"])
            print("Loss:",self.histories[name]["meanSquared error"])
            print("f1 score",self.histories[name]["f1Score"])
            print("Recall",self.histories[name]["recallScore"])
        return self.histories
    def external_input(self):
        external_data = pd.DataFrame([{
            "loan_amnt": 15000,
            "funded_amnt": 15000,
            "funded_amnt_inv": 15000,
            "term": "36 months",
            "int_rate": 12.5,
            "installment": 500,
            "grade": "B",
            "sub_grade": "B3",
            "emp_title": "Engineer",
            "emp_length": "5 years",
            "home_ownership": "RENT",
            "annual_inc": 60000,
            "verification_status": "Verified",
            "issue_d": "Dec-2015",
            "pymnt_plan": "n"
        }])

        return external_data
    def predict_external(self):
        ex = self.external_input()

        print("Before encoding:", ex['term'].values)

        for col, le in self.encoders.items():

            ex[col] = ex[col].astype(str).str.strip()

            value = ex[col].iloc[0]

            print("Checking:", col, "Value:", value)

            if value not in le.classes_:
                raise ValueError(f"Unknown category '{value}' in column '{col}'")

            ex[col] = le.transform(ex[col])

        print("After encoding:", ex['term'].values)

        ex[self.nums_col_ac] = self.scaler.transform(ex[self.nums_col_ac])

        for name, model in self.models.items():
            prediction = model.predict(ex)
            result = "Default" if prediction[0] == 1 else "Fully Paid"
            print(name, "Prediction:", result)
if __name__=='__main__':
    a=LoanDefault()
    result=a.Model_Training()
    names = list(result.keys())
    scores = [result[n]["Accuracy"] for n in names]
    plt.plot(names, scores, marker='o', label='ACCURACY')
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.legend()
    plt.grid(True)
    plt.show()
    p=a.predict_external()
    
