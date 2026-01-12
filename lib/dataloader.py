import torch
import numpy as np
import torch.utils.data
from lib.normalization import NScaler, MinMax01Scaler, MinMax11Scaler, StandardScaler, ColumnMinMaxScaler


class StandardScaler:
    """
    Standard the input
    """

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean
    

    
def normalize_dataset(data, normalizer, column_wise=False):
    if normalizer == 'max01':
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax01Scaler(minimum, maximum)
        data = scaler.transform(data)
        print('Normalize the dataset by MinMax01 Normalization')
    elif normalizer == 'max11':
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax11Scaler(minimum, maximum)
        data = scaler.transform(data)
        print('Normalize the dataset by MinMax11 Normalization')
    elif normalizer == 'std':
        if column_wise:
            mean = data.mean(axis=0, keepdims=True)
            std = data.std(axis=0, keepdims=True)
        else:
            mean = data.mean()
            std = data.std()
        scaler = StandardScaler(mean, std)
        data = scaler.transform(data)
        print('Normalize the dataset by Standard Normalization')
    elif normalizer == 'None':
        scaler = NScaler()
        data = scaler.transform(data)
        print('Does not normalize the dataset')
    elif normalizer == 'cmax':
        #column min max, to be depressed
        #note: axis must be the spatial dimension, please check !
        scaler = ColumnMinMaxScaler(data.min(axis=0), data.max(axis=0))
        data = scaler.transform(data)
        print('Normalize the dataset by Column Min-Max Normalization')
    else:
        raise ValueError
    return data, scaler

def split_data_by_days(data, val_days, test_days, interval=60):
    '''
    :param data: [B, *]
    :param val_days:
    :param test_days:
    :param interval: interval (15, 30, 60) minutes
    :return:
    '''
    T = int((24*60)/interval)
    test_data = data[-T*test_days:]
    val_data = data[-T*(test_days + val_days): -T*test_days]
    train_data = data[:-T*(test_days + val_days)]
    return train_data, val_data, test_data

def split_data_by_ratio(data, val_ratio, test_ratio):
    data_len = data.shape[0]
    test_data = data[-int(data_len*test_ratio):]
    val_data = data[-int(data_len*(test_ratio+val_ratio)):-int(data_len*test_ratio)]
    train_data = data[:-int(data_len*(test_ratio+val_ratio))]
    return train_data, val_data, test_data

def data_loader(X,Xdo, Y, batch_size, shuffle=True, drop_last=True):
    cuda = True if torch.cuda.is_available() else False
    TensorFloat = torch.cuda.FloatTensor if cuda else torch.FloatTensor
    X,Xdo, Y = TensorFloat(X), TensorFloat(Xdo),TensorFloat(Y)
    data = torch.utils.data.TensorDataset(X, Xdo,Y)
    dataloader = torch.utils.data.DataLoader(data, batch_size=batch_size,
                                             shuffle=shuffle, drop_last=drop_last)
    return dataloader





def load():
        cat_data = np.load('/path/data/NYC/npy2019_data_1hour.npy')  
        time=np.load('/path/NYC/ext2019_hour_Matrix.npy')
       
        
        y= np.concatenate([cat_data[i:i+3] for i in range(4,len(cat_data)-2)],
                                    axis=0)
        ytime=np.concatenate([time[i:i+3] for i in range(4,len(time)-2)],
                                    axis=0)
        cat_data = np.concatenate([cat_data[i:i+3] for i in range(len(cat_data)-6)],
                                    axis=0)
        
        time = np.concatenate([time[i:i+3] for i in range(len(time)-6)],
                                    axis=0)
        
        
        return cat_data.reshape(-1,3,69,69),time.reshape(-1,3,24),y.reshape(-1,3,69,69),ytime.reshape(-1,3,24)
    




def get_dataloader(args,
                    scaler_axis=(0,
                                 1,
                                 2,
                                 3),
                    ):
    data={}
    cat_data,time,y,ytime=load()
    split_line1 = int(len(cat_data) * 0.6)
    split_line2 = int(len(cat_data) * 0.8)
    split_y1=int(len(y) * 0.6)
    split_y2=int(len(y) * 0.8)

   
   
        
    data['x_train'] = cat_data[:split_line1,:,:,:]
    data['x_test']=cat_data[split_line1:split_line2,:,:,:] 
    data['x_val']=cat_data[split_line2:,:,:,:]
        
    data['xtime_train'] = time[:split_line1,:,:]
    data['xtime_test']=time[split_line1:split_line2,:,:] 
    data['xtime_val']=time[split_line2:,:,:]
        
    data['y_train'] = y[:split_y1,:,:,:]
    data['y_test']=y[split_y1:split_y2,:,:,:] 
    data['y_val']=y[split_y2:,:,:,:]

    
    data['do_x_train'] = data['x_train'].transpose(0,1,3,2)
    data['do_x_test'] = data['x_test'].transpose(0,1,3,2)
    
    data['do_x_val'] = data['x_val'].transpose(0,1,3,2)

        
     
   
    scaler1 = StandardScaler(mean=data['x_train'].mean(axis=scaler_axis),
                            std=data['x_train'].std(axis=scaler_axis))
    do_scaler1 = StandardScaler(mean=data['do_x_train'].mean(axis=scaler_axis),
                                    std=data['do_x_train'].std(axis=scaler_axis))
    scaler2 = StandardScaler(mean=data['x_val'].mean(axis=scaler_axis),
                            std=data['x_val'].std(axis=scaler_axis))
    do_scaler2 = StandardScaler(mean=data['do_x_val'].mean(axis=scaler_axis),
                                    std=data['do_x_val'].std(axis=scaler_axis))
    scaler3 = StandardScaler(mean=data['x_test'].mean(axis=scaler_axis),
                            std=data['x_test'].std(axis=scaler_axis))
    do_scaler3 = StandardScaler(mean=data['do_x_test'].mean(axis=scaler_axis),
                                    std=data['do_x_test'].std(axis=scaler_axis))
   
    
    data['x_train'] = scaler1.transform(data['x_train'])
    data['y_train'] = scaler1.transform(data['y_train'])
    data['do_x_train'] = do_scaler1.transform(data['do_x_train'])
    data['x_val'] = scaler2.transform(data['x_val'])
    data['y_val'] = scaler2.transform(data['y_val'])
    data['do_x_val'] = do_scaler2.transform(data['do_x_val'])
    data['x_test'] = scaler3.transform(data['x_test'])
    data['y_test'] = scaler3.transform(data['y_test'])
    data['do_x_test'] = do_scaler3.transform(data['do_x_test'])
    
    train_dataloader = data_loader(data['x_train'], data['y_train'],data['xtime_train'], args.batch_size, shuffle=True, drop_last=True)
   
    
    if len(data['x_val']) == 0:
        val_dataloader = None
    else:
        val_dataloader = data_loader(data['x_val'],data['y_val'], data['xtime_val'],args.batch_size, shuffle=False, drop_last=True)
       
    test_dataloader = data_loader(data['x_test'],data['y_test'],data['xtime_test'],args.batch_size, shuffle=False, drop_last=False)
    
    return train_dataloader, val_dataloader,test_dataloader, scaler1,scaler2,scaler3


if __name__ == '__main__':
    import argparse
  
    # parser = argparse.ArgumentParser(description='PyTorch dataloader')
    # parser.add_argument('--dataset', default=DATASET, type=str)
    # parser.add_argument('--num_nodes', default=NODE_NUM, type=int)
    # parser.add_argument('--val_ratio', default=0.1, type=float)
    # parser.add_argument('--test_ratio', default=0.2, type=float)
    # parser.add_argument('--lag', default=12, type=int)
    # parser.add_argument('--horizon', default=12, type=int)
    # parser.add_argument('--batch_size', default=64, type=int)
    # args = parser.parse_args()
    # train_dataloader, val_dataloader, test_dataloader, scaler1,scaler2,scaler3 = get_dataloader(args, normalizer = 'std', tod=False, dow=False, weather=False, single=True)
    load()