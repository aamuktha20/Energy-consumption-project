#!/usr/bin/env python
# coding: utf-8

# In[3]:


from tkinter import *
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import joblib

main = tkinter.Tk()
main.title("Empowering energy efficiency IOT driven smart meter data analysis with ml for precise energy consumption prediction")
main.geometry("1000x650")
main.config(bg='purple1')
title = tkinter.Label(main, text="Empowering energy efficiency IOT driven smart meter data analysis with ml for precise energy consumption prediction",justify='center')

title.grid(column=0, row=0)
font=('times', 15, 'bold')
title.config(bg='dark orange', fg='white')
title.config(font=font)
title.config(height=3,width=100)
title.place(x=50,y=5)

global filename
global x,y,x_train,x_test,y_train,y_test
global df

global path,labels,cnn_model

def upload():
    global path
    global df
    path  = filedialog.askopenfilename(initialdir="Datasets")
    text.delete('1.0',tkinter.END)
    df = pd.read_csv(path)
    text.insert(tkinter.END,path+'Loaded\n\n')
    text.insert(tkinter.END,df.head())

def preprocessing():
    global df,x,y,x_train,x_test,y_train,y_test,predict
    
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df['hour'] = df['DateTime'].dt.hour
    df['day'] = df['DateTime'].dt.day
    df['month'] = df['DateTime'].dt.month
    df = df.drop(['DateTime'],axis=1)
    # Create a count plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.show()
    x = df.drop(['TotalUsage'],axis = 1)
    y = df['TotalUsage']
    text.insert(tkinter.END,'\n\n----preprocessing------\n\n')
    text.insert(tkinter.END,'X-shape'+str(x.shape[0])+'  Y-shape'+str(y.shape[0]))
    
def splitting():
    global df,labels
    global x,y,x_train,x_test,y_train,y_test,predict
    x_train, x_test, y_train, y_test = train_test_split(x,y, test_size = 0.30, random_state = 42)
    from sklearn.preprocessing import StandardScaler
    import numpy as np
    # Initialize the StandardScaler
    scaler = StandardScaler()
    # Fit the scaler on the training data and transform both training and test data
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    text.insert(tkinter.END,'\n\n-------Splitting-----\n\n')
    text.insert(tkinter.END,"X-train"+str(x_train.shape)+ ", Y-train"+str(y_train.shape)) 
    text.insert(tkinter.END,"\n\n X-test"+str(x_test.shape)+ ", Y-test"+str(y_test.shape)) 

# Define empty lists to store metrics
a = []
b = []
c = []

def performance_metrics(algorithm, predict, testY):
    mse = mean_squared_error(testY, predict)
    mae = mean_absolute_error(testY, predict)
    r2 = r2_score(testY, predict)
    a.append(mse)
    b.append(mae)
    c.append(r2)
    print(algorithm + ' Mean Squared Error: {:.4f}'.format(mse))
    print(algorithm + ' Mean Absolute Error: {:.4f}'.format(mae))
    print(algorithm + ' R^2 Score: {:.4f}'.format(r2))

    # Plotting best-fit line
    plt.scatter(testY, predict)
    plt.plot([testY.min(), testY.max()], [testY.min(), testY.max()], '--r', lw=2)  # best-fit line
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.title(algorithm + ' Predictions vs True Values')
    plt.show()
    text.insert(tkinter.END,'\n\n-------'+algorithm+'------------\n' )
    text.insert(tkinter.END,algorithm + ' Mean Squared Error: {:.4f}'.format(mse)+'\n')
    text.insert(tkinter.END,algorithm + ' Mean Absolute Error: {:.4f}'.format(mae)+'\n')
    text.insert(tkinter.END,algorithm + ' R^2 Score: {:.4f}'.format(r2)+'\n')
    
# File path to save the model

def  KNN():
    from sklearn.neighbors import KNeighborsRegressor
    import joblib  

    knn_model_path = 'model/KNN_model.pkl'

    if os.path.exists(knn_model_path):
        knn_model = joblib.load(knn_model_path)
    else:
        knn_model = KNeighborsRegressor(n_neighbors=5)  # You can adjust the number of neighbors as needed
        knn_model.fit(x_train, y_train)

        joblib.dump(knn_model, knn_model_path)

    y_pred_knn = knn_model.predict(x_test)

    performance_metrics('K-Nearest Neighbors Regressor', y_pred_knn, y_test)

def ETR():
    from sklearn.ensemble import ExtraTreesRegressor

    # Define the model path for Extra Trees Regressor
    etr_model_path = 'model/ExtraTreesRegressor.pkl'

    if os.path.exists(etr_model_path):
        # Load the model from the pkl file
        etr = joblib.load(etr_model_path)
    else:
        # Create and train the Extra Trees Regressor
        etr = ExtraTreesRegressor()
        etr.fit(x_train, y_train)
        # Save the trained model to a file
        if not os.path.exists('model'):
            os.makedirs('model')
        joblib.dump(etr, etr_model_path)

    # Make predictions and calculate metrics
    y_pred_etr = etr.predict(x_test)
    performance_metrics('ExtraTreesRegressor', y_pred_etr, y_test)

    
def compare():
#showing all algorithms performance values
    #showing all algorithms performance values
    columns = ["Algorithm Name","MSE","MAE","R2_Score"]
    values = []
    algorithm_names = ["KNN Regressor", "ExtraTrees Regressor"]
    for i in range(len(algorithm_names)):
        values.append([algorithm_names[i],a[i],b[i],c[i]])
        
    temp = pd.DataFrame(values,columns=columns)
    temp
    text.insert(tkinter.END,'\n\n----------------compare ata-------------\n\n')
    text.insert(tkinter.END,temp)
 
def predict():
    global path
    model_file = 'model/ExtraTreesRegressor.pkl'
    path  = filedialog.askopenfilename(initialdir="DATASET")
    text.delete('1.0',tkinter.END)
    test = pd.read_csv(path)
    test['DateTime'] = pd.to_datetime(test['DateTime'])

    test['hour'] = test['DateTime'].dt.hour
    test['day'] = test['DateTime'].dt.day
    test['month'] = test['DateTime'].dt.month
    test = test.drop(['DateTime'], axis = 1)
    # Drop the original "DateTime" column if not needed anymore
    etr=joblib.load(model_file)
    predict = etr.predict(test)
    text.delete('1.0',tkinter.END)
    text.insert(tkinter.END,'\n\n----------------Test Data-------------\n\n')
    text.insert(tkinter.END,str(predict)+'\n')
        
bgcolor='seagreen'
textcolor='black'    
fg='white'
buttonwidth=170
font=('times', 15, 'bold')
uploadButton = Button(main, text="Upload Dataset",command=upload)
uploadButton.config(bg=bgcolor, fg=fg)
uploadButton.place(x=50,y=100,width=buttonwidth)
uploadButton.config(font=font)

uploadButton = Button(main, text="Pre Processing ",command=preprocessing)
uploadButton.config(bg=bgcolor, fg=fg)
uploadButton.place(x=250,y=100,width=buttonwidth)
uploadButton.config(font=font)

uploadButton = Button(main, text="Splitting",command=splitting)
uploadButton.config(bg=bgcolor, fg=fg)
uploadButton.place(x=450,y=100,width=buttonwidth)
uploadButton.config(font=font)


uploadButton = Button(main, text="K-NN",command=KNN)
uploadButton.config(bg=bgcolor,fg=fg)
uploadButton.place(x=650,y=100,width=buttonwidth)
uploadButton.config(font=font)

uploadButton = Button(main, text="ExtraTrees ",command=ETR)
uploadButton.config(bg=bgcolor,fg=fg)
uploadButton.place(x=850,y=100,width=buttonwidth)
uploadButton.config(font=font)

uploadButton = Button(main, text="predict",command=predict)
uploadButton.config(bg=bgcolor, fg=fg)
uploadButton.place(x=1050,y=100,width=buttonwidth)
uploadButton.config(font=font)

font1 = ('times', 12, 'bold')
text=Text(main,height=25,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=200)
text.config(font=font1)

main.mainloop()
    


# In[ ]:




