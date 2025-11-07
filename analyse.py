import os, sys, datetime, numpy as np, tensorflow as tf, cv2, matplotlib.pyplot as plt
from tensorflow import keras

def analyse(img_path):
    if not os.path.isfile('brain_tumor_model.h5'):
        print('MODEL NOT FOUND – run train.py first')
        return
    if not os.path.isfile(img_path):
        print(f'IMAGE NOT FOUND: {img_path}')
        return

    model   = keras.models.load_model('brain_tumor_model.h5')
    classes = [l.strip() for l in open('classes.txt').readlines()]

    img = keras.preprocessing.image.load_img(img_path, target_size=(224,224))
    x   = tf.expand_dims(tf.keras.preprocessing.image.img_to_array(img),0)/255.0
    pred = model.predict(x,verbose=0)[0]

    idx   = np.argmax(pred)
    label = classes[idx]
    conf  = pred[idx]

    # ---- create unique folder ----
    folder = f"Prediction_{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
    os.makedirs(folder, exist_ok=True)

    # ---- visualisation ----
    orig = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    fig,(ax1,ax2)=plt.subplots(1,2,figsize=(14,6))
    ax1.imshow(orig); ax1.axis('off')
    col = 'green' if 'no' in label.lower() else 'red'
    ax1.set_title(f'{label}\\n{conf:.1%}', fontsize=16, color=col, fontweight='bold')

    bars = ax2.bar(classes, pred,
                   color=['#ff4444','#ff8800','#aa00ff','#00aa00'][:len(classes)])
    ax2.set_ylim(0,1); ax2.set_title('Probability')
    for b,p in zip(bars,pred):
        ax2.text(b.get_x()+b.get_width()/2, p+0.02, f'{p:.1%}', ha='center')

    plt.tight_layout()
    out_png = os.path.join(folder,'result.png')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()

    # ---- console output ----
    print('\n'+'='*60)
    print('BRAIN TUMOR PREDICTION')
    print('='*60)
    print(f'Prediction : {label}')
    print(f'Confidence : {conf:.1%}')
    print('\nProbabilities:')
    for c,p in zip(classes,pred):
        print(f'   {c} : {p:.1%}')
    print(f'\nResult folder : {folder}')
    print('='*60)
    print('NOT A MEDICAL DIAGNOSIS – consult a doctor')
    print('='*60)

if len(sys.argv)<2:
    print('Usage: python analyse.py <image_path>')
    sys.exit(1)
analyse(sys.argv[1])
