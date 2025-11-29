#include<iostream>
using namespace std;
void nanu(int arr[],int n){
    int i,j;
    for(i=n-1;i>=1;i--){
        for(j=0;j<=i-1;j++){
            if(arr[j]>arr[j+1]){
        
        int temp = arr[j];
        arr[j] = arr[j+1] ;
        arr[j+1] = temp;
    }
        }
    }

    cout<<"After sorting array"<<endl;
    for(i=0;i<n;i++){
        cout<<arr[i]<<" ";
    }
}

int main(){
    int n;
    cout<<"Enter the number of elements"<<endl;
    cin>>n;
    int arr[n];
    for(int i=0;i<n;i++){
        cin>>arr[i];
    }

    nanu(arr,n);

}