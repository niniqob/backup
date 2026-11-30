# 1.    მოცემულია ფაილი 01.csv, რომელშიც სვეტი  Attack  არის
# დამოკიდებული სვეტი(მიუთითებს  კიბერშეტევა მოხდა  თუ არა),
# უპასუხეთ ქვევით მოცემულ კითხვებს (5 ქულა)
# • შეამოწმეთ  შეიცავენ სვეტები გამოტოვებულ ელემენტებს თუ არა და შეავსეთ  მედიანით.
# დაყავით მონაცემები  სატრენინგოდ და სატესტოდ,  სატესტო ზომად აიღეთ 25% და მოახდინეთ
# X  სვეტების სკალირება RobustScaler  ის გამოყენებით (1 ქულა)
# • გამოიყენეთ ალგორითმი  LogisticRegression ბიბლიოთეკიდან sklearn.linear_model
# და ააგეთ roc_curve  -გამოთვალეთ ასევე სატესტო score  და
# აჩვენეთ რამდენად კარგი მოდელი გამოვიდა-აღწერეთ თქვენი სიტყვებით (4 ქულა)
#


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

data = pd.read_csv("01.csv")

# გამოტოვებული მნიშვნელობების შემოწმება და მედიანით შევსება
print(data.isnull().sum())
data = data.fillna(data.median())
print(data.isnull().sum())

# X და y, split 25%
y = data['Attack']
X = data.drop('Attack', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

# სკალირება: fit მხოლოდ train-ზე
scaler = RobustScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# მოდელი და score
model = LogisticRegression()
model.fit(X_train, y_train)
print("score:", model.score(X_test, y_test))

# ROC
probability = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, probability)
print("AUC:", roc_auc_score(y_test, probability))

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

# კომენტარი: score და AUC 1-თან რაც უფრო ახლოსაა, მით უკეთესია მოდელი.
# ROC მრუდი ზედა მარცხენა კუთხესთან ახლოს ნიშნავს, რომ მოდელი კიბერშეტევას
# კარგად ასხვავებს ჩვეულებრივი ტრაფიკისგან.


ინგენოვნ-
# მოცემულია ფაილი loan_approval.csv, რომელშიც სვეტი Loan_Approved არის დამოკიდებული
# ცვლადი, ხოლო ყველა დანარჩენი დამოუკიდებელია. უპასუხეთ ქვემოთ მოცემულ კითხვებს (5 ქულა)
#
# გამოთვალეთ ახალი სვეტი profit შემდეგი პირობით: profit = Monthly_Income − Monthly_Debt − Monthly_Rent,
# შემდეგ წაშალეთ სვეტები (Monthly_Income, Monthly_Debt) (1 ქულა)
# შექმენით ახალი სვეტი totaldependent = Children + Other_Dependents და წაშალეთ ორივე სვეტი (1 ქულა)
# დაყავით მონაცემები სატრენინგო და სატესტო ნაწილებად, სატესტო ზომა 30%, მოახდინეთ სკალირება StandardScaler-ით
# და გამოიყენეთ GaussianNB ალგორითმი sklearn.naive_bayes ბიბლიოთეკიდან,
# ალგორითმს მიუთითეთ პარამეტრი priors=[0.3, 0.7] და შეაფასეთ, რამდენად კარგია მოდელი (3 ქულა)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

data = pd.read_csv("loan_approval.csv")

# 1. profit და ორი სვეტის წაშლა
data['profit'] = data['Monthly_Income'] - data['Monthly_Debt'] - data['Monthly_Rent']
data.drop(['Monthly_Income', 'Monthly_Debt'], axis=1, inplace=True)

# 2. totaldependent და ორი სვეტის წაშლა
data['totaldependent'] = data['Children'] + data['Other_Dependents']
data.drop(['Children', 'Other_Dependents'], axis=1, inplace=True)
print(data.head())

# 3. split 30%, სკალირება, GaussianNB
y = data['Loan_Approved']
X = data.drop('Loan_Approved', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = GaussianNB(priors=[0.3, 0.7])
model.fit(X_train, y_train)
print("score:", model.score(X_test, y_test))

# კომენტარი: score არის accuracy, ანუ სწორად დაკლასიფიცირებული განაცხადების წილი.
# 0.7-თან ახლოს საშუალო ხარისხის მოდელია, 0.9+ ძალიან კარგია.

ოლდ:

# ამოცანა 1 (Untitled15): მოდელების შედარება
# პირობა
#
# მოცემულია ფაილი classification.csv,
# რომელშიც ცვლადი gender (Male/Female) არის დამოკიდებული ცვლადი,
# ხოლო ყველა სხვა ცვლადი დამოუკიდებელია. უპასუხეთ ქვემოთ მოცემულ კითხვებს (5 ქულა).
#
# gender გადაიყვანეთ რიცხვით ფორმატში (Male = 1, Female = 0). nose_long და
# nose_wide სვეტებისგან შექმენით ახალი სვეტი NoseArea, forehead_width_cm და
# forehead_height_cm-ისგან ForeheadArea, ძველი სვეტები წაშალეთ (1 ქულა)
# დაყავით მონაცემები სატრენინგოდ და სატესტოდ, სატესტო ზომად გამოიყენეთ 30%.
# გამოიყენეთ LinearRegression, გამოთვალეთ score (1 ქულა)
# იმავე სატრენინგო და სატესტო მონაცემებზე გამოიყენეთ GaussianNB და გამოთვალეთ score (1 ქულა)
# შეადარეთ შედეგები და კომენტარის სახით დაწერეთ, რატომ განსხვავდებიან (2 ქულა)

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

data = pd.read_csv("classification.csv")
data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})

data['NoseArea'] = data['nose_long'] * data['nose_wide']
data.drop(['nose_long', 'nose_wide'], axis=1, inplace=True)

data['ForeheadArea'] = data['forehead_width_cm'] * data['forehead_height_cm']
data.drop(['forehead_width_cm', 'forehead_height_cm'], axis=1, inplace=True)

y = data['gender'].values
X = data.drop(['gender'], axis=1).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
print(model.score(X_test, y_test))        # ~0.80

model = GaussianNB()
model.fit(X_train, y_train)
print(model.score(X_test, y_test))        # ~0.96
# GaussianNB classification-ისთვის განკუთვნილი მოდელია,
# ხოლო LinearRegression რეგრესიისთვის გამოიყენება.
# LinearRegression-ის score არის R2, GaussianNB-ის კი Accuracy.
# ამიტომ მათი score-ები პირდაპირ შესადარებელი არ არის.
# განსხვავება გამოწვეულია მოდელების მუშაობის განსხვავებული პრინციპით.



# 2.    მოცემულია ფაილი 02.csv, რომელშიც მიზნობრივი ცვლადი არის  Server_Status-ამოცანის მიზანია
# მოხდეს სერვერის სტატუსის კლასიფიკაცის  შემდეგი მოცემულობით( 0=Normal, 1=Warning, 2=Critical),
# უპასუხეთ  ქვევით მოცემულ კითხვებს  (5  ქულა)
# • შეამოწმეთ არის თუ არა გამოტოვებული  მონაცემები სვეტებში და შეავსეთ შესაბამისი სვეტების მედიანით (1 ქულა)
# • Pipeline  ის გამოყენებ ით  გააერთიანეთ ორი  პროცედურა  : StandardScaler  და
# GaussianNB(ბიბლიოთეკიდან sklearn.naive_bayes)  ,
# და გამოთვალეთ სატესტო score-სატესტო ზომად აიღეთ  25% (4 ქულა)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB

data = pd.read_csv("02.csv")

# გამოტოვებული მნიშვნელობები: შემოწმება და მედიანით შევსება
print(data.isnull().sum())
data = data.fillna(data.median())
print(data.isnull().sum())

# X და y (0 = Normal, 1 = Warning, 2 = Critical)
y = data['Server_Status']
X = data.drop('Server_Status', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

# Pipeline: სკალირება + მოდელი
pipe = Pipeline(steps=[
    ('scaler', StandardScaler()),
    ('algo', GaussianNB())
])
pipe.fit(X_train, y_train)
print("score:", pipe.score(X_test, y_test))

# კომენტარი: სამკლასიანი ამოცანაა და score არის accuracy,
# ანუ სწორად დაკლასიფიცირებული სერვერების წილი.
# „მოდელის Accuracy არის 73%, რაც ნიშნავს, რომ სატესტო მონაცემების 85% სწორად დააკლასიფიცირა.
# მოდელი განსაზღვრავს სერვერის სამ შესაძლო სტატუსს: Normal, Warning და Critical.“



ინგენ:
# მოცემულია ფაილი customer_churn.csv, რომელშიც სვეტი Churn არის დამოკიდებული ცვლადი (target).
# უპასუხეთ ქვემოთ მოცემულ კითხვებს (5 ქულა)
#
# სვეტები (Returned_Orders, Late_Deliveries, Support_Tickets) გააერთიანეთ ერთ სვეტად
# Service_Issues + ოპერაციის გამოყენებით და სამივე სვეტი წაშალეთ (1 ქულა)
# დაყავით მონაცემები სატრენინგო და სატესტო ნაწილებად, სატესტო ზომა 20%, გამოიყენეთ
# DecisionTreeClassifier sklearn.tree ბიბლიოთეკიდან და ააგეთ roc_curve. ასევე გამოთვალეთ
# სატესტო score და განსაზღვრეთ, რამდენად კარგად შეუძლია მოდელს კლიენტის წასვლის (churn) პროგნოზირება (4 ქულა)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, roc_auc_score

data = pd.read_csv("customer_churn.csv")

# 1. Service_Issues
data['Service_Issues'] = data['Returned_Orders'] + data['Late_Deliveries'] + data['Support_Tickets']
data.drop(['Returned_Orders', 'Late_Deliveries', 'Support_Tickets'], axis=1, inplace=True)
print(data.head())

# 2. split 20%, DecisionTreeClassifier, ROC
y = data['Churn']
X = data.drop('Churn', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)
print("train score:", model.score(X_train, y_train))
print("test score:", model.score(X_test, y_test))

probability = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, probability)
print("AUC:", roc_auc_score(y_test, probability))

plt.plot(fpr, tpr)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

# კომენტარი: მოდელი ... (ჩაწერე score და AUC-ის მიხედვით)

ოლდ:

# ამოცანა 2 (2.ipynb): სკალირება, DecisionTree, ROC
# პირობა
#
# მოცემულია იგივე classification.csv ფაილი.
# მონაცემები მოამზადეთ წინა ამოცანის მსგავსად (gender, NoseArea, ForeheadArea).
# უპასუხეთ კითხვებს (10 ქულა).
#
# დაყავით მონაცემები სატრენინგოდ და სატესტოდ (სატესტო ზომა 40%),
# MinMaxScaler-ით მოახდინეთ სკალირება (2 ქულა)
# გამოიყენეთ DecisionTreeClassifier (max_depth=10),
# გამოთვალეთ სატრენინგო და სატესტო score და დაწერეთ, აქვს თუ არა ადგილი overfitting-ს (3 ქულა)
# ააგეთ roc_curve და გამოთვალეთ AUC (3 ქულა)
# კომენტარის სახით განმარტეთ ROC მრუდი (2 ქულა)


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_curve, roc_auc_score

data = pd.read_csv("classification.csv")
data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})
data['NoseArea'] = data['nose_long'] * data['nose_wide']
data.drop(['nose_long', 'nose_wide'], axis=1, inplace=True)
data['ForeheadArea'] = data['forehead_width_cm'] * data['forehead_height_cm']
data.drop(['forehead_width_cm', 'forehead_height_cm'], axis=1, inplace=True)

y = data['gender'].values
X = data.drop(['gender'], axis=1).values

# --- 1. split ჯერ, სკალირება მერე ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- 2. DecisionTree ---
classifier = DecisionTreeClassifier(max_depth=10)
classifier.fit(X_train, y_train)
print(classifier.score(X_train, y_train))
print(classifier.score(X_test, y_test))

# --- 3. ROC ---
probability = classifier.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, probability)
print(roc_auc_score(y_test, probability))
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")




# 3.    მოცემულია ფაილი 03.csv, რომლის მიზანიც  არის რეგრესიის გამოყენებით მოახდინოთ Traffic_GB ის
# პროგნოზირება  (  მიზნობრივი ცვლადი არის Traffic_GB), უპასუხეთ ქვევით მოცემულ კითხვას (5 ქულა)
# • დაყავით მონაცემები სატრენინგოდ და სატესტოდ,  სკალირებისთვის გამოიყენეთ MinMaxScaler
# და გამოიყენეთ Ridge  ის ალგორითმი  ბიბლიოთეკიდან  sklearn.linear_model,
# შეაფასეთ რამდენად კარგი მოდელი გამოვიდა და ახალი მონაცემისთვის გამოთვალეთ პროგნოზირებული მნიშვნელობა


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge

data = pd.read_csv("03.csv")
print(data.isnull().sum())          # შესამოწმებლად, პირობა შევსებას არ ითხოვს

y = data['Traffic_GB']
X = data.drop('Traffic_GB', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# სკალირება
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# მოდელი
model = Ridge()
model.fit(X_train, y_train)
print("R2:", model.score(X_test, y_test))

# ახალი მონაცემის პროგნოზი
print(X.columns.tolist())           # სვეტების რიგი, ახალი მონაცემი ამავე რიგით ჩაწერე
new_data = pd.DataFrame([[1.0, 0.5, 0.2]], columns=X.columns)    # შეცვალე გამოცდის მნიშვნელობებით
new_data_scaled = scaler.transform(new_data)                     # იგივე scaler
print("პროგნოზი:", model.predict(new_data_scaled))

# კომენტარი: score არის R². 1-თან ახლოს ნიშნავს, რომ მოდელი
# Traffic_GB-ის ცვალებადობის დიდ ნაწილს ხსნის და კარგი მოდელია.


ინგენ:
# მოცემულია ფაილი apartment_price.csv, რომელშიც სვეტი Price_USD არის დამოკიდებული ცვლადი,
# ხოლო ყველა დანარჩენი დამოუკიდებელია. უპასუხეთ ქვემოთ მოცემულ კითხვებს (5 ქულა)
#
# შექმენით სვეტი Usable_Area_m2 შემდეგი სვეტების კომბინაციით (Indoor_Area_m2, Balcony_Area_m2) (1 ქულა)
# დაყავით მონაცემები სატრენინგო და სატესტო ნაწილებად, სატესტო ზომა 25%,
# გამოიყენეთ RandomForestRegressor ალგორითმი
# sklearn.ensemble ბიბლიოთეკიდან, შეაფასეთ სატესტო score და
# ასევე გამოთვალეთ პროგნოზი ახალი მონაცემის საფუძველზე (4 ქულა)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("apartment_price.csv")

# 1. Usable_Area_m2 = შიდა + აივნის ფართი
data['Usable_Area_m2'] = data['Indoor_Area_m2'] + data['Balcony_Area_m2']

# 2. split 25%, RandomForestRegressor
y = data['Price_USD']
X = data.drop('Price_USD', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1)

model = RandomForestRegressor()
model.fit(X_train, y_train)
print("R2:", model.score(X_test, y_test))

# ახალი მონაცემის პროგნოზი: Usable_Area_m2 სვეტიც უნდა შეიცავდეს და ბოლოშია
print(X.columns.tolist())
new_data = pd.DataFrame([[75, 6, 3, 8, 10, 81]], columns=X.columns)   # შეცვალე გამოცდის მნიშვნელობებით
print("პროგნოზი:", model.predict(new_data))

# კომენტარი: score არის R². 1-თან ახლოს კარგია.

ოლდ:
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("mobile_Price.csv")
data.dropna(axis=0, inplace=True)
print(data.corr(numeric_only=True)['Price_GEL'])      # 1. კორელაცია

y = data['Price_GEL']
X = data.drop('Price_GEL', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

model = LinearRegression()
model.fit(X_train, y_train)
print("LinearRegression:", model.score(X_test, y_test))

model1 = DecisionTreeRegressor()
model1.fit(X_train, y_train)
print("DecisionTree:", model1.score(X_test, y_test))



# 4.    მოცემულია ფაილი 04.csv, რომელშიც რეგრსიის გამოყენებით  უნდა მოახდნოთ Energy_kWh ის
# სვეტის პროგნოზირება, უპასუხეთ ქვევით მოცემულ კითხვებს (5 ქულა)
# • შეამოწმეთ გამოტოვებული მონაცემები და შეავსეთ მედიანით. გამოთვალეთ კორელაციის მატრიცა  და
# შეამოწმეთ რომელ სვეტებს შორის არსებობს მაღალი კორელაცია (კოეფიციენტის
# აბსოლიტური მნიშვნელობა იყოს 0.65  ზე მეტი ) (1 ქულა)
# • დაყავით მონაცემები სატრენინგო და სატესტოდ, სატესტო ზომა იყოს 20%, სკალირება განახორციელეთ StandardScaler
# ის გამოყენებით და PCA ით შეამცირეთ განზომილება 2 სვეტამდე-  გამოიყენეთ LinearRegression ის მოდელი
# ბიბლიოთეკიდან sklearn.linear_model  - რამდენად კარგი  მოდელი გამოვიდა? ახალ მონაცემებზე დაყრდნობით
# გამოთვალეთ პროგნოზირებული მნიშვნელობა (4 ქულა )


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

data = pd.read_csv("04.csv")

# გამოტოვებული მნიშვნელობები
print(data.isnull().sum())
data = data.fillna(data.median())

# კორელაციის მატრიცა და წყვილები, სადაც |r| > 0.65
corr = data.corr()
print(corr)
for i in range(len(corr.columns)):
    for j in range(i + 1, len(corr.columns)):
        if abs(corr.iloc[i, j]) > 0.65:
            print(corr.columns[i], corr.columns[j], corr.iloc[i, j])
# zemot nawilebis magivrad es ori xazi :  corr = data.corr()
#print(corr[(corr.abs() > 0.65) & (corr.abs() < 1)])

# split 20%
y = data['Energy_kWh']
X = data.drop('Energy_kWh', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

# სკალირება
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# PCA 2 სვეტამდე
pca = PCA(n_components=2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

# მოდელი
model = LinearRegression()
model.fit(X_train, y_train)
print("R2:", model.score(X_test, y_test))
print("ახსნილი ვარიაცია:", pca.explained_variance_ratio_, sum(pca.explained_variance_ratio_))

# ახალი მონაცემის პროგნოზი: scaler → pca → model
print(X.columns.tolist())
new_data = pd.DataFrame([[1.0, 0.9, 0.5, 0.1, 0.8]], columns=X.columns)
new_data_scaled = scaler.transform(new_data)
new_data_pca = pca.transform(new_data_scaled)
print("პროგნოზი:", model.predict(new_data_pca))

# კომენტარი: R² გვიჩვენებს, რამდენად კარგად ხსნის მოდელი Energy_kWh-ს.
# PCA-ს შემდეგ 2 კომპონენტი ინფორმაციის ნაწილს ინახავს (ახსნილი ვარიაცია ზემოთ),
# ამიტომ score შეიძლება უფრო დაბალი იყოს, ვიდრე თავდაპირველ მონაცემებზე.


ინგენოვ:
# მოცემულია ფაილი Sales_Prediction.csv, რომელშიც სვეტი Revenue_USD არის დამოკიდებული ცვლადი,
# ხოლო ყველა დანარჩენი დამოუკიდებელია. უპასუხეთ ქვემოთ მოცემულ კითხვებს (5 ქულა)
#
# გამოთვალეთ კორელაციის მატრიცა, განსაზღვრეთ, რომელი სვეტებია ერთმანეთთან მაღალ კორელაციაში.
# რამდენ სვეტს აქვს კორელაცია 0.7-ზე მეტი? ჩასვით კორელაციის მატრიცის სკრინშოტი (1 ქულა)
# დაყავით მონაცემები სატრენინგო და სატესტო ნაწილებად, მოახდინეთ StandardScaler-ით სკალირება
# და PCA-ს გამოყენებით შეამცირეთ განზომილება 3 სვეტამდე, გამოიყენეთ LinearRegression მოდელი
# sklearn.linear_model ბიბლიოთეკიდან და შეაფასეთ score, რამდენად კარგია მოდელი (4 ქულა)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression

data = pd.read_csv("Sales_Prediction.csv")

# 1. კორელაციის მატრიცა
corr = data.corr()
print(corr)
print(corr[(corr.abs() > 0.7) & (corr.abs() < 1)])        # მხოლოდ |r| > 0.7

high = (corr.abs() > 0.7) & (corr.abs() < 1)
print("წყვილების რაოდენობა:", int(high.sum().sum() / 2))
print("სვეტები მაღალი კორელაციით:", list(corr.columns[high.any()]))

plt.imshow(corr, cmap='coolwarm')                          # დიაგრამა სკრინშოტისთვის
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.show()

# 2. split, StandardScaler, PCA(3), LinearRegression
y = data['Revenue_USD']
X = data.drop('Revenue_USD', axis=1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

pca = PCA(n_components=3)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)
print("R2:", model.score(X_test, y_test))
print(pca.explained_variance_ratio_, sum(pca.explained_variance_ratio_))






# 5.    მოცემულია  ფაილი 05.csv, რომელზე დაყრდნობითაც უნდა მოახდინოთ ქსელის მომხმარებელთა
# სეგმენტაცია(კლასტერინგ), დაადგინეთ scatter ჩარტით რამდენი კლასტერია,  იპოვეთ KMeans  ის
# მეშვეობით შესაბამისი კლასტერი და ჩასვით თავდაპირველ ცხრილში,აგრეთვე განალაგეთ ცენტრები დიაგრამაზე (5 ქულა)

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = pd.read_csv("05.csv")
# თუ ფაილში id სვეტია, კლასტერინგამდე მოაშორე:
# data = data.drop('id', axis=1)

# 1. scatter: რამდენი ჯგუფი ჩანს?
plt.scatter(data.iloc[:, 0], data.iloc[:, 1])
plt.xlabel(data.columns[0])
plt.ylabel(data.columns[1])
plt.show()

# 2. KMeans (n_clusters შეცვალე იმის მიხედვით, რამდენიც scatter-ზე დაინახე)
X = data.values
kmeans = KMeans(n_clusters=3)
data['cluster'] = kmeans.fit_predict(X)      # კლასტერი ჩავსვით თავდაპირველ ცხრილში
print(data.head())

# 3. გაფერადებული დიაგრამა ცენტრებით
plt.scatter(X[:, 0], X[:, 1], c=data['cluster'])
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=90, c='black')
plt.xlabel(data.columns[0])
plt.ylabel(data.columns[1])
plt.show()

print(kmeans.cluster_centers_)

# კომენტარი: scatter-ზე ჩანს 3 ბუნებრივი ჯგუფი, ამიტომ n_clusters=3.
# ცენტრები (შავი წერტილები) თითოეული სეგმენტის საშუალო მომხმარებელს გამოხატავს.
ინგენოვ:
# მოცემულია ფაილი customer_segmentation.csv, თქვენი ამოცანაა მომხმარებლების სეგმენტაცია
# (კლასტერიზაცია) მათი Annual_Income და Spending_Score-ის მიხედვით. scatter ჩარტით განსაზღვრეთ
# კლასტერების რაოდენობა, გამოიყენეთ KMeans ალგორითმი და იპოვეთ კლასტერები, თავდაპირველ dataframe-ში
# შექმენით ახალი სვეტი cluster და ჩასვით მნიშვნელობები, .value_counts() ბრძანებით დაადგინეთ თითოეული
# კლასტერის ზომა, ასევე დიაგრამაზე აჩვენეთ ცენტროიდები (5 ქულა)


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

data = pd.read_csv("customer_segmentation.csv")

# 1. scatter: რამდენი კლასტერია?
plt.scatter(data['Annual_Income'], data['Spending_Score'])
plt.xlabel("Annual_Income")
plt.ylabel("Spending_Score")
plt.show()

# 2. KMeans მხოლოდ ამ ორ სვეტზე
X = data[['Annual_Income', 'Spending_Score']].values
kmeans = KMeans(n_clusters=5)                 # შეცვალე scatter-ზე დანახული რაოდენობით
data['cluster'] = kmeans.fit_predict(X)
print(data.head())
print(data['cluster'].value_counts())

# 3. დიაგრამა ცენტროიდებით
plt.scatter(X[:, 0], X[:, 1], c=data['cluster'])
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=90, c='black')
plt.xlabel("Annual_Income")
plt.ylabel("Spending_Score")
plt.show()

# კომენტარი: scatter-ზე ჩანს ... ბუნებრივი ჯგუფი, ამიტომ n_clusters = ...



# მოცემულია ფაილი mobile_segmentation.csv, რომელიც შეიცავს მობილური ოპერატორის აბონენტების მონაცემებს: Monthly_Data_Usage_GB (თვიური ინტერნეტ-მოხმარება) და Monthly_Mobile_Spending_GEL (თვიური ხარჯი ლარებში). უპასუხეთ კითხვებს.
#
# scatter ჩარტით განსაზღვრეთ, მიახლოებით რამდენი კლასტერი უნდა იყოს (2 ქულა)
# KMeans-ის inertia_-ს საშუალებით ააგეთ გრაფიკი k = 1-დან 7-მდე და silhouette_score-ით დაადასტურეთ k-ს არჩევანი (3 ქულა)
# დაატრენინგეთ საბოლოო მოდელი, მოახდინეთ პროგნოზირება, გამოთვალეთ silhouette_score და აჩვენეთ გაფერადებული მონაცემები, ცენტროიდები შავად (3 ქულა)
# კომენტარის სახით აღწერეთ, რას წარმოადგენს თითოეული კლასტერი (2 ქულა)


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

data = pd.read_csv("mobile_segmentation.csv")
data.dropna(axis=0, inplace=True)
X = data[['Monthly_Data_Usage_GB', 'Monthly_Mobile_Spending_GEL']].values

# --- 1. scatter ---
plt.scatter(X[:, 0], X[:, 1])
plt.xlabel("Monthly_Data_Usage_GB")
plt.ylabel("Monthly_Mobile_Spending_GEL")
plt.show()

# --- 2. elbow + silhouette ---
inertia = []
for k in range(1, 8):
  kmeans = KMeans(n_clusters=k)
  kmeans.fit(X)
  inertia.append(kmeans.inertia_)
plt.plot(range(1, 8), inertia)
plt.xlabel("k")
plt.ylabel("inertia")
plt.show()

for k in range(2, 8):
  label = KMeans(n_clusters=k).fit_predict(X)
  print(k, silhouette_score(X, label))

# --- 3. საბოლოო მოდელი ---
final_model = KMeans(n_clusters=5)
predicted_label = final_model.fit_predict(X)
print(silhouette_score(X, predicted_label))

plt.scatter(X[:, 0], X[:, 1], c=predicted_label)
plt.scatter(final_model.cluster_centers_[:, 0], final_model.cluster_centers_[:, 1], s=90, c='black')
plt.show()

print(final_model.cluster_centers_)

