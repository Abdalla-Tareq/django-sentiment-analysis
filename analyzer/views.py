# analyzer/views.py

from django.shortcuts import render
from django.contrib.auth.decorators import login_required
from django.urls import reverse
import requests
from .forms import SentimentForm
from .ml_logic.predictor import predict_sentiment_local

# --- 💡 استيراد الدالة المطلوبة لإصلاح CSRF ---
from django.middleware.csrf import get_token

# --- مكتبات DRF ---
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.authentication import SessionAuthentication
from .serializers import SentimentRequestSerializer, SentimentResponseSerializer

# -----------------------------------------------------------------
# العرض رقم 1: الواجهة الأمامية (Frontend View - التي تعرض HTML)
# -----------------------------------------------------------------

@login_required # هذا يحمي الصفحة (يطلب تسجيل الدخول)
def analyze_page(request):
    form = SentimentForm()
    result = None

    if request.method == 'POST':
        form = SentimentForm(request.POST)
        if form.is_valid():
            text_to_analyze = form.cleaned_data['text']
            
            # 1. تحديد عنوان الـ API الداخلي
            api_url = request.build_absolute_uri(reverse('api_predict'))

            # --- 💡 هذا هو الإصلاح ---
            
            # 2. احصل على الـ CSRF token من الطلب الرئيسي
            csrf_token = get_token(request)
            
            # 3. قم بإعداد الـ headers لإرسال الـ token
            headers = {
                'X-CSRFToken': csrf_token,
                'Referer': request.build_absolute_uri('/')
            }
            # ---------------------------

            try:
                # 4. إرسال الطلب إلى الـ API الخاص بنا
                response = requests.post(
                    api_url, 
                    json={"text": text_to_analyze},
                    cookies=request.COOKIES,  # لإثبات تسجيل الدخول
                    headers=headers           # لإثبات الأمان (CSRF)
                )

                if response.status_code == 200:
                    result = response.json() # النتيجة من الـ API
                else:
                    result = {"error": f"API Error: {response.status_code} - {response.text}"}
            
            except requests.exceptions.ConnectionError:
                result = {"error": "لا يمكن الاتصال بخدمة الـ API الداخلية."}
            except Exception as e:
                result = {"error": f"An unexpected error occurred: {str(e)}"}


    return render(request, 'analyzer/analyze_page.html', {
        'form': form, 
        'result': result
    })


# -----------------------------------------------------------------
# العرض رقم 2: الواجهة الخلفية (Backend API View - التي تعرض JSON)
# -----------------------------------------------------------------

class SentimentPredictAPI(APIView):
    """
    نقطة النهاية (Endpoint) الخاصة بالـ API لتحليل المشاعر.
    """
    # هذا يخبر DRF أن يستخدم نظام تسجيل الدخول الخاص بـ Django
    authentication_classes = [SessionAuthentication] 
    # هذا يمنع أي شخص غير مسجل الدخول من استخدام الـ API
    permission_classes = [IsAuthenticated] 

    def post(self, request, *args, **kwargs):
        # 1. التحقق من صحة المدخلات باستخدام الـ Serializer
        request_serializer = SentimentRequestSerializer(data=request.data)
        if not request_serializer.is_valid():
            return Response(request_serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        # 2. استخراج النص
        text = request_serializer.validated_data['text']

        try:
            # 3. استدعاء النموذج (الدماغ)
            sentiment, confidence = predict_sentiment_local(text)

            # 4. تجهيز المخرجات باستخدام الـ Serializer
            response_data = {'sentiment': sentiment, 'confidence': confidence}
            response_serializer = SentimentResponseSerializer(response_data)
            
            # 5. إرجاع النتيجة كـ JSON
            return Response(response_serializer.data, status=status.HTTP_200_OK)
        
        except Exception as e:
            return Response(
                {"error": f"Model prediction error: {str(e)}"}, 
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )