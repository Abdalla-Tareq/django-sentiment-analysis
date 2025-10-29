# analyzer/urls.py
from django.urls import path
from . import views

urlpatterns = [
    # هذا هو المسار الذي يعرض صفحة الـ HTML
    path('', views.analyze_page, name='analyze_page'), 
]