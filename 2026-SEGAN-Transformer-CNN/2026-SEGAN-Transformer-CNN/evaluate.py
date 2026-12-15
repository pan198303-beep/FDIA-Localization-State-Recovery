import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import (Conv2D, AvgPool2D, Input)
import numpy as np
import tensorflow as tf
#import keras
#
from sklearn.model_selection import train_test_split
import pandas as pd
from tensorflow.keras.layers import Input, Dense, Dropout, LayerNormalization
from tensorflow.keras.models import Model

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.metrics import BinaryAccuracy
from tensorflow.keras.callbacks import EarlyStopping

# y = all_df['marker']
# x = all_df.drop('marker', axis=1)
# # reshape为二维
# b=np.zeros(x.shape[0]*16).reshape(x.shape[0],16)
# a=np.hstack((x,b)).reshape(x.shape[0],12,12)
# # 给数据增加一个维度，使数据和网络结构匹配
# x = a.reshape(a.shape[0], 12, 12, 1)
# y=np.eye(5)[y]
# print('y',y.shape)

#
# ndarray = all_df.values
# # x1 = all_df.iloc[:, 0:131].values
# # x2 = all_df.iloc[:, 170:301].values
# # x = np.hstack((x1,x2))
# x = all_df.iloc[:, 0:340].values
# y = all_df.iloc[:,340:360].values
#
# # #fuliye
# # fs = 1
# # f, t, Zxx = signal.stft(x, fs, nperseg=33)
# # real=np.real(Zxx)
# # imag=np.imag(Zxx)
# # real = np.expand_dims(real, axis=1)
# # imag = np.expand_dims(imag, axis=1)
#
# # 把标签换成独热
# c = np.zeros(y.shape[0] * 19).reshape(y.shape[0], 19)
# y = np.hstack((y, c))
# for i in range(y.shape[0]):
#     # 返回数列中非0项
#     a = y[i][y[i] != 0]
#     a = [int(i) for i in a]
#     d = np.zeros(39)
#     for idx in a:
#         d[idx] = 1
#     y[i] = d
#
# # #reshape为二维  无幅度
# # b=np.zeros(x.shape[0]*27).reshape(x.shape[0],27)
# # a=np.hstack((x,b)).reshape(x.shape[0],17,17)
# # # 给数据增加一个维度，使数据和网络结构匹配
# # x = np.expand_dims(a, axis=1)
# # # x=np.concatenate((x,real,imag),axis=1)
# # x = x.transpose(0,3,2,1)
# # print(x.shape)
#
# #reshape为二维  有幅度
# b=np.zeros(x.shape[0]*21).reshape(x.shape[0],21)
# a=np.hstack((x,b)).reshape(x.shape[0],19,19)
# # 给数据增加一个维度，使数据和网络结构匹配
# x = a.reshape(a.shape[0], 19, 19)
# print(x.shape)

all_df = pd.read_csv("data/14/att8.0.2_0.001.csv")  #14
ndarray = all_df.values

# x = all_df.iloc[:, 0:136].values
# y = all_df.iloc[:,136:144].values

x1 = all_df.iloc[:, 0:54].values
x2 = all_df.iloc[:, 68:122].values
x = np.hstack((x1,x2))
y = all_df.iloc[:,136:144].values


# 把标签换成独热 14
c = np.zeros(y.shape[0] * 6).reshape(y.shape[0], 6)
y = np.hstack((y, c))
for i in range(y.shape[0]):
    # 返回数列中非0项
    a = y[i][y[i] != 0]
    a = [int(i) for i in a]
    d = np.zeros(14)
    for idx in a:
        d[idx] = 1
    y[i] = d

#reshape为二维 无幅度 14
b=np.zeros(x.shape[0]*13).reshape(x.shape[0],13)
x=np.hstack((x,b)).reshape(x.shape[0],11,11,1)
# 给数据增加一个维度，使数据和网络结构匹配
print(x.shape)

# #reshape为二维 有幅度 14
# b=np.zeros(x.shape[0]*8).reshape(x.shape[0],8)
# x=np.hstack((x,b)).reshape(x.shape[0],12,12,1)
# # 给数据增加一个维度，使数据和网络结构匹配
# print(x.shape)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=10)

def CoordAtt(x, reduction=32):
    def coord_act(x):
        tmpx = tf.nn.relu6(x + 3) / 6
        x = x * tmpx
        return x

    x_shape = x.get_shape().as_list()
    [b, h, w, c] = x_shape
    x_h = AvgPool2D(pool_size=(1, w), strides=1)(x)
    x_w = AvgPool2D(pool_size=(h, 1), strides=1)(x)
    x_w = tf.transpose(x_w, [0, 2, 1, 3])

    y = tf.concat([x_h, x_w], axis=1)
    mip = max(8, c // reduction)
    y = Conv2D(mip, (1, 1), strides=1, activation=coord_act, name='ca_conv1')(y)

    x_h, x_w = tf.split(y, num_or_size_splits=2, axis=1)
    x_w = tf.transpose(x_w, [0, 2, 1, 3])
    a_h = Conv2D(c, (1, 1), strides=1, activation=tf.nn.sigmoid, name='ca_conv2')(x_h)
    a_w = Conv2D(c, (1, 1), strides=1, activation=tf.nn.sigmoid, name='ca_conv3')(x_w)

    out = x * a_h * a_w

    return out


def catranscnn_model(input_shape, num_labels):
    inputs = Input(shape=input_shape)
    x = inputs
    x = LayerNormalization()(x)
    x = tf.keras.layers.Conv2D(3, 1, padding="same", activation='relu')(x)
    xcon = tf.concat([x, inputs,], axis=3)
    x = CoordAtt(xcon)
    x = tf.concat([x, xcon ], axis=3)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x, x)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(8, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x1, x1)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(8, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)

    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)

    x = tf.concat([x1, inputs, x, x2], axis=3)
    x = tf.keras.layers.Flatten()(x)
    outputs = Dense(num_labels, activation='sigmoid')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def cacnn_model(input_shape, num_labels):
    inputs = Input(shape=input_shape)
    x = inputs
    x = LayerNormalization()(x)
    x = tf.keras.layers.Conv2D(3, 1, padding="same", activation='relu')(x)
    xcon = tf.concat([x, inputs,], axis=3)
    x = CoordAtt(xcon)
    x = tf.concat([x, xcon ], axis=3)


    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)

    x = tf.concat([x, x2], axis=3)
    x = tf.keras.layers.Flatten()(x)
    outputs = Dense(num_labels, activation='sigmoid')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def transcnn_model(input_shape, num_labels):
    inputs = Input(shape=input_shape)
    x = inputs
    x = LayerNormalization()(x)
    x = tf.keras.layers.Conv2D(3, 1, padding="same", activation='relu')(x)
    x = tf.concat([x, inputs,], axis=3)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x, x)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(4, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x1, x1)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(4, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)

    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)
    x2 = tf.keras.layers.Conv2D(16, 3, padding="same", activation='relu')(x2)

    x = tf.concat([x1, inputs, x, x2], axis=3)
    x = tf.keras.layers.Flatten()(x)
    outputs = Dense(num_labels, activation='sigmoid')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def catrans_model(input_shape, num_labels):
    inputs = Input(shape=input_shape)
    x = inputs
    x = LayerNormalization()(x)
    x = tf.keras.layers.Conv2D(3, 1, padding="same", activation='relu')(x)
    xcon = tf.concat([x, inputs,], axis=3)
    x = CoordAtt(xcon)
    x = tf.concat([x, xcon ], axis=3)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x, x)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(8, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)

    x1 = tf.keras.layers.MultiHeadAttention(num_heads=8, key_dim=8)(x1, x1)
    x1 = LayerNormalization()(x1+x)
    x3 = Dense(8, activation='sigmoid')(x1)
    x1 = LayerNormalization()(x3 + x1)



    x = tf.concat([x1, x,], axis=3)
    x = tf.keras.layers.Flatten()(x)
    outputs = Dense(num_labels, activation='sigmoid')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model

def translstm_model(input_shape, num_labels):
    inputs = Input(shape=input_shape)


    x = tf.keras.layers.MultiHeadAttention(key_dim=8, num_heads=8, dropout=0.1)(inputs, inputs)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = LayerNormalization(epsilon=1e-6)(x)
    res = x + inputs

    # Feed Forward Part
    x = tf.keras.layers.Dense(128, activation='relu')(res)
    x = tf.keras.layers.Dropout(0.1)(x)
    x = tf.keras.layers.Dense(inputs.shape[-1], activation='relu')(x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x)

    x = tf.keras.layers.LSTM(128, activation='tanh', return_sequences=True)(x)
    x = tf.keras.layers.LSTM(128, activation='tanh')(x)

    x = tf.keras.layers.Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    outputs = Dense(num_labels, activation='sigmoid')(x)
    model = Model(inputs=inputs, outputs=outputs)
    return model



model = catranscnn_model(input_shape=x_train.shape[1:], num_labels=y_train.shape[1])
#model = cbam_model(input_shape=x_train.shape[1:], num_labels=y_train.shape[1])
# 读取权重到新模型
model.load_weights(r'./model_data/14/catransCNN',)
y_pred = model.predict(x_test)
from sklearn.metrics import accuracy_score
# 对y进行展平
zero=np.zeros((y_pred.shape[0],y_pred.shape[1]))
for i in range(y_pred.shape[0]):
    d = np.zeros(y_test.shape[1])
    # >获得true和false向量，enumerate获取一个索引列表
    a=[n for n, x in enumerate(y_pred[i]>0.5) if x]
    for idx in a:
        d[idx] = 1
    zero[i]=d

y_pred=zero.reshape((y_pred.shape[0],-1))
print('jueduizhunquelv',accuracy_score(y_test,y_pred))

y_pred=zero.reshape((-1,))
y_test=y_test.reshape((-1,))

import sklearn
print(sklearn.metrics.classification_report(y_test,y_pred,digits=4))
