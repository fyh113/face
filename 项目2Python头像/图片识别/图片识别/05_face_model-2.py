# 局部二值模式直方图人脸识别模型

# 用os模块中的方法读取文件
import os
# 应用numpy 作为矩阵转换
import numpy as np
import cv2 as cv

# sklearn中的数据预处理模块
import sklearn.preprocessing as sp

# 建立追踪器进行人脸检测并圈定，不显示非人脸照片
face_detector = cv.CascadeClassifier("haar\\face.xml")

# 定义方法，读取图片文件
def read_data(directory):
    #判断是不是文件夹
    if not os.path.isdir(directory):
        raise IOError("the directory",directory,"doesn't exist")

    faces_dir = {}#这个字典主要用来存储训练的人脸数据
    # curdir 代表的是当前目录，subdirs代表的是当前目录的所有子目录
    for curdir,subdirs,files in os.walk(directory):
        for jpeg in (
            file for file in files if file.endswith(".jpg")
        ):
            path = os.path.join(curdir,jpeg)
            #获取文件标签
            label = path.split(os.path.sep)
            # print(label)
            label = label[-2]
            if label not in faces_dir:
                faces_dir[label] = []
            else:
                faces_dir[label].append(path)

    #数据预处理
    codec = sp.LabelEncoder()
    codec.fit(list(faces_dir.keys()))

    x,y,z = [],[],[]
    for label,filenames in faces_dir.items():
        for filename in filenames:
            # 局部二值模式模型只处理灰度图，所以需要转换为GRAY
            bgr = cv.imread(filename)
            gray = cv.cvtColor(bgr,cv.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray,1.1,2,minSize=(100,100))
            for l,t,w,h in faces:
                a,b = int(w/2),int(h/2)
                x.append(gray[t:t+h,l:l+w])
                # transform:将字符串转换成数值
                y.append(int(codec.transform([label])[0]))
                cv.ellipse(bgr,(l+a,t+b),(a,b),0,0,360,(255,0,255),2)
                z.append(bgr)
    y = np.array(y)
    return codec,x,y,z

codec,train_x,train_y,train_z = read_data("faces\\training")
# print(codedc,train_x,train_y,train_z)

_,test_x,test_y,test_z = read_data("faces\\testing")
# print(_,test_x,test_y,test_z)

# 局部二值模式直方图人脸识别模型

model = cv.face.LBPHFaceRecognizer_create()
model.train(train_x,train_y)  # 监督学习的方式
pred_test_y = [] # 接收预测的答案
for x in test_x:
    y = model.predict(x)
    # print("y",y)
    pred_test_y.append(y[0])

# 将模型预测的结果展示出来
escape = False
while not escape:
    # code:真实值   pred_code:预测值
    for code,pred_code,image in zip(test_y,pred_test_y,test_z):
        # print("code",code)
        # print("pred_code",pred_code)
        # print("image",image)
        # inverse_transform：反转，将数值转换成对应的字符串
        label =codec.inverse_transform([code])
        print("label",label)
        label = label[0]
        pred_label = codec.inverse_transform([pred_code])
        print("pred_label",pred_label)
        # 可视化显示文本内容
        text = "{}{}{}".format(label,"==" if label == pred_label else "!=",pred_label )
        cv.putText(image,text,(10,60),cv.FONT_HERSHEY_SIMPLEX,2,(255,255,255),6)
        cv.imshow("Recognizing face...",image)
        # 1000ms切换到下一帧  防止陷入死循环
        if cv.waitKey(1000) == 27:
            escape = True
            break



