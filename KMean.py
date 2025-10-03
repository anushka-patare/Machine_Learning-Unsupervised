import numpy as np
import pandas as pd
from copy import deepcopy
from matplotlib import pyplot as plt

def MarvellousKMean():
    print("_________________________________________")

    #set three centers,the model should predict  similar results 

    center_1 = np.array([1,1])
    print(center_1)
    print("__________________________________________")
    center_2 = np.array([5,5])
    print(center_2)
    print("___________________________________________")
    center_3 = np.array([8,1])
    print(center_3)
    print("____________________________________________")

    #Generate random data and center it to the three centers

    data_1 = np.random.randn(7,2) + center_1
    print("elements of first cluster with size"+str(len(data_1)))
    print(data_1)
    print("______________________________________________")
    data_2 = np.random.randn(7,2)+center_2
    print("elements of second cluster with size"+str(len(data_2)))
    print(data_2)
    print("______________________________________________")
    data_3 = np.random.randn(7,2)+center_3
    print("elements of first cluster with size"+str(len(data_1)))
    print(data_3)
    print("______________________________________________")
    data = np.concatenate((data_1,data_2,data_3),axis = 0)
    print("size of complete data set "+str(len(data)))
    print(data)
    print("________________________________________________")
    plt.scatter(data[:,0],data[:,1],s=7)
    plt.title("Marvellous Infosystems : Input dataset")
    plt.show()
    print("_________________________________________________")

    #Number of clusters

    k=3

    #Number of training data

    n = data.shape[0]
    print("total number of elements are",n)
    print("________________________________________________")

    #Number of features in the data

    c = data.shape[1]
    print("Total number of featutres are ",c)
    print("_________________________________________________")

    #Generate random centers , here we use sigma and mean to ensure it represent the whole data

    mean = np.mean(data,axis = 0)
    print("value of mean",mean)
    print("_________________________________________________")

    #Calculate standard deviation

    std = np.std(data,axis = 0)
    print("value of std",std)
    print("______________________________________________")

    centers = np.random.randn(k,c)*std + mean
    print("random points are",centers)
    print("________________________________________________")

    #Plot the data and the centers generated as random

    plt.scatter(data[:,0],data[:,1],c='r',s=7)
    plt.scatter(centers[:,0],centers[:,1],marker = "*",c='g',s=150)
    plt.title("Marvellous Infosystems : Input Dataset with random centroid *")
    plt.show()
    print("___________________________________________________")

    centers_old= np.zeros(centers.shape)   #to store old centers
    centers_new = deepcopy(centers)        #Store new centers

    print("values of old centroids")
    print(centers_old)
    print("____________________________________________________")

    print("Values of new centroids")
    print(centers_new)
    print("___________________________________________________")

    data.shape
    clusters = np.zeros(n)
    distances = np.zeros((n,k))

    print("Initial distances are")
    print(distances)
    print("____________________________________________________")

    error = np.linalg.norm(centers_new - centers_old)
    print("value of error is",error)

    #When after an update the estimate of that center stays the same,exit loop

    while error != 0:
        print("Value of error is",error)
        #Measure the distance to every center
        print("Measure the distance to every centers")
        for i in range(k):
            print("Iteration number",i)
            distances[:,i] = np.linalg.norm(data - centers[i],axis = 1)

        #assign all training data to closest center
        clusters = np.argmin(distances,axis = 1)

        centers_old = deepcopy(centers_new)

        #Calculate mean for every cluster and update the center 

        for i in range(k):
            centers_new[i] = np.mean(data[clusters == i],axis = 0)
        error = np.linalg.norm(centers_new - centers_old)

        #end of while

        centers_new
        #Plot the data and the centers generated as random

        plt.scatter(data[:,0],data[:,1],s=7)
        plt.scatter(centers_new[:,0],centers_new[:,1],marker = "*",c='g',s=150)
        plt.title('Marvellous Infosystem : Final data with centroid')
        plt.show()

    def main():
        print("-----Marvellous Infosystems------")

        print("unsupervised Machne Learning")

        print("Clustering using K Mean Algorithm")

        MarvellousKMean()

    if __name__ == "__main__":
        main()