from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    trip_distance: float = Field(ge=0)
    duration_minutes: float = Field(ge=0)
    passenger_count: float = Field(ge=0)
    pickup_hour: int = Field(ge=0, le=23)
    pickup_day_of_week: int = Field(ge=0, le=6)
    PULocationID: int = Field(ge=0)
    DOLocationID: int = Field(ge=0)
    VendorID: int = Field(ge=0)


class PredictionResponse(BaseModel):
    predicted_fare: float
    currency: str = "USD"
    model_name: str
    model_version: str
    model_alias: str = "champion"