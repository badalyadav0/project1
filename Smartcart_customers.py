import pandas as pd
import seaborn as sns
df=pd.read_csv('smartcart_customers1.csv')
df.drop(['ID'],axis=1,inplace=True)
df.head()
# handleing missinng values

df['Income']=df["Income"].fillna(df['Income'].median())
df.isnull().sum()
# feature engineering
# age
df['age']=2026-df['Year_Birth']
# joining
df['Dt_Customer']=pd.to_datetime(df['Dt_Customer'],dayfirst=True)
refrence_date=df['Dt_Customer'].max()
df['Customer_tensure_days']=(refrence_date-df['Dt_Customer']).dt.days
# total spending
df['total_spending']=df['MntWines']+df['MntFruits']+df['MntMeatProducts']+df['MntFishProducts']+df['MntSweetProducts']+df['MntGoldProds']
#  total kids

df['total_childs']=df['Kidhome']+df['Teenhome']
# handling education
df['Education'].value_counts()
df['Education']=df['Education'].replace({'Graduation':'Graduate',"2n Cycle":"Undergraduate","Basic":"Undergraduate","PhD":"Postgraduate",'Master':'Postgraduate'})
df['Education'].value_counts()
# handleinng marital status
df["Marital_Status"].value_counts()
df["Living_with"]=df["Marital_Status"].replace({'Married':'Partner','Together':'Partner','Single':'alone','Divorced':'alone','Absurd':'alone','Widow':'alone','Alone':'alone','Absurd':'alone','YOLO':'alone'})
# drop columns
df.columns
col=['Year_Birth','Kidhome','Teenhome','Dt_Customer']
spending=['MntWines','MntFruits','MntMeatProducts','MntFishProducts','MntSweetProducts','MntGoldProds']
colum=col+spending
clean_data=df.drop(columns=colum)
clean_data.head()
# outlier
col=['Income','Recency','Response','age','total_spending','total_childs']
sns.pairplot(clean_data[col])
clean_data=clean_data[(clean_data['age']<90)]
clean_data=clean_data[(clean_data['Income']<600_000)]
# creating co relation matrix
corr=clean_data.corr(numeric_only=True)
import  matplotlib.pyplot as plt
plt.figure(figsize=(18,10))

sns.heatmap(corr,annot=True,cmap='coolwarm')
from sklearn.preprocessing import LabelEncoder , OneHotEncoder
one=OneHotEncoder()
cat=['Education','Living_with']
encoded=one.fit_transform(clean_data[cat])
enc_df=pd.DataFrame(encoded.toarray(),columns=one.get_feature_names_out(cat),index=clean_data.index)
encoded_df=pd.concat([clean_data.drop(columns=cat),enc_df],axis=1)
x=encoded_df.drop(columns=['Marital_Status'])
x.head()
encoded_df=pd.concat([clean_data.drop(columns=cat),enc_df],axis=1)
x=encoded_df.drop(columns=['Marital_Status'])
x.head()
# dimension reduction
from sklearn.decomposition import PCA
pca=PCA(n_components=3)
x_pca=pca.fit_transform(x_scaled)
# data visualization
fig=plt.figure(figsize=(18,10))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2])
ax.set_xlabel('pca1')
ax.set_ylabel('pca2')
ax.set_zlabel('pca3')
ax.set_title("3d projection")
pca.explained_variance_ratio_
# clustering
wcss=[]
for k in range(1,21):
    kmean=KMeans(n_clusters=k)
    kmean.fit_predict(x_pca)
    wcss.append(kmean.inertia_)
    
from kneed import KneeLocator
knee=KneeLocator(range(1,21),wcss,curve='convex',direction='decreasing')
print('optimal k value',knee.elbow)
plt.plot(range(1,21),wcss,marker='o')
plt.xlabel('k')
plt.ylabel('wcss')
# silhouette socre
from sklearn.metrics import silhouette_score
scores=[]
for k in range(2,21):
    kmeans=KMeans(n_clusters=k,random_state=42)
    label=kmeans.fit_predict(x_pca)
    score=silhouette_score(x_pca,label)
    scores.append(score)
k_range=range(2,21)
# with plt.xkcd():
fig,ax1=plt.subplots(figsize=(8,6))
# ax1=plt.subplot(2,2,1)
ax1.plot(k_range,wcss[:len(k_range)],marker='o',color='blue')
ax1.set_xlabel('k')
ax1.set_ylabel('wcss')
# ax=plt.subplot(2,2,2)
ax2=ax1.twinx()
ax2.plot(range(2,21),scores[:len(k_range)],marker='+',color='y',linestyle='--')
ax2.set_xlabel('k')
ax2.set_ylabel('scores')
# plt.style.use('dark_background')
    
plt.grid(True)
from sklearn.cluster import KMeans
kmean=KMeans(n_clusters=4)
label=kmean.fit_predict(x_pca)
fig=plt.figure(figsize=(18,10))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2],c=label)
plt.style.use('default')
from sklearn.cluster import AgglomerativeClustering
angg_clf=AgglomerativeClustering(n_clusters=4,linkage='ward')
labels_agg=angg_clf.fit_predict(x_pca)
fig=plt.figure(figsize=(8,6))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2],c=labels_agg)
from sklearn.cluster import DBSCAN
dv=DBSCAN(eps=0.1,min_samples=5)
label=dv.fit_predict(x_pca)
fig=plt.figure(figsize=(18,11))
ax=fig.add_subplot(111,projection='3d')
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2],c=label)
# Charecterization
x['clusters']=labels_agg
pal=['red','green','yellow','blue']
sns.countplot(x=x['clusters'],palette=pal,hue=x['clusters'])
sns.scatterplot(x=x['total_spending'],y=x['Income'],hue=x['clusters'],palette=pal)
# summuraize
summry=x.groupby('clusters').mean()
print(summry)