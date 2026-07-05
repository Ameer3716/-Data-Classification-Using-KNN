from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import pandas as pd
iris=load_iris()
df=pd.DataFrame(iris.data,columns=iris.feature_names)
df['target']=iris.target
print(df.head())
print(df.shape)
print(iris.target_names)
scalar=StandardScaler()
X_scaled=scalar.fit_transform(iris.data)
print(X_scaled[:5])
X_train,X_test,Y_train,Y_test=train_test_split(X_scaled,iris.target,test_size=0.2,random_state=42)
print (X_train.shape[0],X_test.shape[0],Y_train.shape[0],Y_test.shape[0])
model=KNeighborsClassifier(n_neighbors=5)
model.fit(X_train,Y_train)
predictions=model.predict(X_test)
print(predictions)
print(Y_test)
print("Accuracy:", accuracy_score(Y_test, predictions))
print("Classification Report:")
print(classification_report(Y_test, predictions,target_names=iris.target_names))
print("Confusion Matrix:")
print(confusion_matrix(Y_test, predictions))
