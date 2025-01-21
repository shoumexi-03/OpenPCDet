class Integration_Max():
    def __init__(self, model, data, **kwargs):
        self.model = model
        self.data = data
        self.kwargs = kwargs

    def integrate(self):
        return max(self.data)