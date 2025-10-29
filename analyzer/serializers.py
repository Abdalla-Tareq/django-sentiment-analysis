# analyzer/serializers.py
from rest_framework import serializers

class SentimentRequestSerializer(serializers.Serializer):
    text = serializers.CharField(trim_whitespace=True)

class SentimentResponseSerializer(serializers.Serializer):
    sentiment = serializers.CharField()
    confidence = serializers.FloatField()