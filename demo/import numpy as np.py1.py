import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

file_path=r"C:\Users\E507\Desktop\demo\testSet.txt"

data =np.loadtxt(file_path)
X=data[:,:2]
y =data[:,2]
X_train, X_test, y_train,y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

kernels = ["linear", "poly", "rbf", "sigmoid"]
for k in kernels:
   if k == "poly":
     clf = SVC(kernel=k, degree=3, C=1.0,gamma="scale")
   else:
       clf =SVC(kernel=k, C=1.0,gamma="scale")
       clf.fit(X_train, y_train)

       train_acc = clf.score(X_train,y_train)
       test_acc = clf.score(X_test, y_test)
       print(f"{k:7s} → 训练精度={train_acc:.2f},测试精度：{test_acc:.2f}")

