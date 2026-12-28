
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// =================================
// KONFIGURASI SOIL MOISTURE
// =================================
#define SOIL_PIN 34

// Kalibrasi tetap
const int NILAI_KERING = 3835;
const int NILAI_BASAH  = 450;

const unsigned long INTERVAL_KIRIM = 1000;

// =================================
// KONFIGURASI WIFI
// =================================
const char* WIFI_SSID = "Verdicaps";
const char* WIFI_PASSWORD = "Verdicaps_103";

// Ganti dengan IP laptop yang menjalankan Flask
const char* SERVER_URL = "http://10.56.220.226:5000/api/soil";

// =================================
// MEMBACA SENSOR
// =================================
int bacaSoilMoisture() {
  const int JUMLAH_SAMPLE = 10;
  long total = 0;

  for (int i = 0; i < JUMLAH_SAMPLE; i++) {
    total += analogRead(SOIL_PIN);
    delay(10);
  }

  return total / JUMLAH_SAMPLE;
}

// =================================
// KONVERSI KE PERSENTASE
// =================================
int hitungPersentase(int nilaiRaw) {
  int persen = map(
    nilaiRaw,
    NILAI_KERING,
    NILAI_BASAH,
    0,
    100
  );

  return constrain(persen, 0, 100);
}

// =================================
// KONEKSI WIFI
// =================================
void koneksiWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Menghubungkan ke Wi-Fi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("Wi-Fi berhasil terhubung!");
  Serial.print("IP ESP32: ");
  Serial.println(WiFi.localIP());
}

// =================================
// KIRIM DATA KE FLASK
// =================================
void kirimData(int nilaiRaw, int kelembapan) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi terputus, mencoba koneksi ulang...");
    koneksiWiFi();
  }

  HTTPClient http;
  http.begin(SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(5000);

  String data =
    "{\"raw\":" + String(nilaiRaw) +
    ",\"moisture\":" + String(kelembapan) + "}";

  int httpResponseCode = http.POST(data);

  Serial.print("Data JSON: ");
  Serial.println(data);

  if (httpResponseCode > 0) {
    Serial.print("HTTP Response: ");
    Serial.println(httpResponseCode);

    if (httpResponseCode == 200) {
      Serial.println("Data berhasil dikirim ke Flask!");
    } else {
      Serial.println("Server menerima respons, periksa statusnya.");
    }
  } else {
    Serial.print("Gagal mengirim data: ");
    Serial.println(http.errorToString(httpResponseCode));
  }

  http.end();
}

// =================================
// SETUP
// =================================
void setup() {
  Serial.begin(115200);

  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_PIN, ADC_11db);
  pinMode(SOIL_PIN, INPUT);

  Serial.println("==============================");
  Serial.println(" VERDICAPS SOIL MONITORING");
  Serial.println("==============================");

  koneksiWiFi();

  Serial.println("Sensor: GPIO 34");
  Serial.println("Komunikasi: Wi-Fi HTTP");
}

// =================================
// LOOP
// =================================
void loop() {
  static unsigned long waktuSebelumnya = 0;

  if (millis() - waktuSebelumnya >= INTERVAL_KIRIM) {
    waktuSebelumnya = millis();

    int nilaiRaw = bacaSoilMoisture();
    int kelembapan = hitungPersentase(nilaiRaw);

    Serial.print("Nilai Sensor: ");
    Serial.print(nilaiRaw);

    Serial.print(" | Kelembapan: ");
    Serial.print(kelembapan);
    Serial.println("%");

    kirimData(nilaiRaw, kelembapan);
    Serial.println("------------------------------");
  }

  delay(10);
}
