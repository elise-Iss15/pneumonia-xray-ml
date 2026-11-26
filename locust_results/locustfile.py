from locust import HttpUser, task, between

class XrayUser(HttpUser):
    wait_time = between(0.5, 2)

    def on_start(self):
        with open("sample.jpg", "rb") as f:
            self.img = f.read()

    @task
    def predict(self):
        self.client.post(
            "/predict",
            files={"file": ("sample.jpg", self.img, "image/jpeg")},
        )
