# YOLOv8 ile Nesne Tespiti ve Sayımı

Kameradan alınan görüntüdeki nesneleri YOLOv8 ile tespit edip sayan ve sonuçları basit bir stok listesinde tutan Python uygulamaları.

## Dosyalar

| Dosya | Açıklama |
| --- | --- |
| `main.py` | Kivy arayüzü: canlı kamerada genel nesne tespiti ve elle stok girişi |
| `app.py` | Kivy arayüzü: canlı boru sayımı ve sayımı stoğa aktarma |
| `app1.py` | Streamlit arayüzü: çekilen fotoğraf üzerinden boru sayımı |
| `sertifika.py` | Yerel HTTPS için kendinden imzalı `cert.pem` ve `key.pem` üretir |
| `yolov8n.pt` | Önceden eğitilmiş YOLOv8 nano modeli |

## Kurulum

```bash
git clone https://github.com/Haci2022/nesne_app.git
cd nesne_app
pip install ultralytics opencv-python numpy kivy streamlit pillow cryptography
```

## Çalıştırma

Masaüstü uygulamaları:

```bash
python main.py
python app.py
```

Web uygulaması:

```bash
python sertifika.py
streamlit run app1.py
```

Başka bir cihazdan bağlanırken tarayıcı, kamera izni için HTTPS ister:

```bash
streamlit run app1.py --server.sslCertFile cert.pem --server.sslKeyFile key.pem
```

## Bilinen sınırlar

- Boru sayımı için eğitilmiş `best.pt` modeli bu depoda yoktur. Dosya bulunamazsa `yolov8n.pt` kullanılır; bu model boruya özel olmadığı için tespit ettiği her nesneyi boru olarak sayar.
- Stok listesi yalnızca bellekte tutulur, uygulama kapanınca silinir.

## Lisans

[Apache License 2.0](LICENSE)
