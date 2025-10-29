# analyzer/forms.py
from django import forms

class SentimentForm(forms.Form):
    text = forms.CharField(
        widget=forms.Textarea(attrs={'rows': 5, 'class': 'form-control'}), 
        label="اكتب النص هنا لتحليله"
    )