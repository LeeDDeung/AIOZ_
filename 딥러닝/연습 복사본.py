import cv2

# ***연습1***
#________________________공용_________________________________
file_path = "/Users/admin/Desktop/opencv/images/sky.jpg"    #
img = cv2.imread(file_path)                                 #
if img is None:                                             #
    print('NO image')                                       #
#------------------------------------------------------------




# else:
#     print('image!')
#     print('image_size:',img.shape)

# cv2.imshow('img:',img)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

# ***연습1*** (원클릭 함수)
# def img_show(image):
#     if image is None:
#         print('NO!! images')
#     else:
#         print('show!! Images')
#         print('image_size', image.shape)
#         cv2.imshow('show:',image)
#         cv2.waitKey(0)
#         cv2.destroyAllWindows()
# img_show(img)

#***연습3***
# img_500 = cv2.resize(img,(500,500))
# print('연습 사이즈 재지정',img_500.shape)

# cv2.imshow('연습2',img_500)
# cv2.waitKey(0)
# cv2.destroyAllWindows()


#***연습 1 함수 기능추가 feat:GPT,,,,,****
def img_show_gpt_ver(image, winname='Image'):
    """
    이미지 출력 공용 함수
    - 이미지 None 체크
    - shape정보 출력
    - 창 이름 변경 가능
    - ESC키 종료 지원
    """
    if image is None:
        print('[ERROR]이미지가 없습니다(None).')
        return
    print('[INFO] 이미지 표시')
    print('-shape:', image.shape)
    print('-dtype:', image.dtype)
    
    cv2.imshow(winname, image)    
    key = cv2.waitKey(0)
    if key == 27:
        print("[INFO] ESC pressed, window closed.")

    cv2.destroyAllWindows()

img_show_gpt_ver(img, "Sky Image")

