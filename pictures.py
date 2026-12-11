from PIL import Image, ImageFilter

picture = Image.open(r"D:\MAN\dataset\val\real\real_0001.jpg")
print("Размер оригинала:", picture.size)


picture.save(r"D:\MAN\bad_jpeg.jpg", quality=20)


blur = picture.filter(ImageFilter.GaussianBlur(radius=3))
blur.save(r"D:\MAN\bad_blur.jpg")

print("Yep")