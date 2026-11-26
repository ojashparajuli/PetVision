from PIL import Image
from dog_classifier import predict_dog_breed
from cat_classifier import predict_breed

# Open dog image
dog_image = Image.open("test_images/guess.jpeg")

# Open cat image
cat_image = Image.open("test_images/guess_cat.jpg")

# Test dog classifier with a PIL image
print("\nDog Predictions:")
print(predict_dog_breed(dog_image))

# Test cat classifier with a PIL image
print("\nCat Predictions:")
print(predict_breed(cat_image))
