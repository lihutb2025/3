import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
file_path=r'C:\Users\E507\Desktop\demo\testSetRBF2.txt'
data=np.loadtxt(file_path)
X=data[:,0:2]
y=data[:,2]
svm_model=SVC(kernel="rbf",C=1.0,gamma='scale')
svm_model.fit(X,y)
print("训练完成！支持向量数量：",len(svm_model.support_))
plt.figure(figsize=(8,6))
for label,marker in zip([-1,1],['o','s']):
    plt.scatter(X[y==label,0],X[y==label,1],marker=marker,label=f"Class{label}")
    x_min,x_max=X[:,0].min()-1,X[:,0].max()+1
    y_min,y_max=X[:,1].min()-1,X[:,1].max()+1
XX,YY=np.meshgrid(
    np.linspace(x_min,x_max,300),
    np.linspace(y_min,y_max,300)
)
Z=svm_model.predict(np.c_[XX.ravel(),YY.ravel()])
Z=Z.reshape(XX.shape)
plt.contourf(XX,YY,Z,alpha=0.25)
plt.scatter(svm_model.support_vectors_[:,0],
            svm_model.support_vectors_[:,1],
            s=80,facecolors='none',edgecolors='k',linewidths=1.5,
            label="Support Vectors"
            )
plt.title("SVM 分类结果（RBF 核）")
plt.xlabel("X1")
plt.ylabel("X2")
plt.legend()
plt.show()