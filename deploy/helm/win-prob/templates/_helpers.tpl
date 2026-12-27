{{- define "winprob.fullname" -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{- define "winprob.labels" -}}
app.kubernetes.io/part-of: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{- define "winprob.serviceAccountName" -}}
{{ include "winprob.fullname" . }}
{{- end -}}

{{- define "winprob.kafkaBootstrap" -}}
{{ include "winprob.fullname" . }}-kafka:9092
{{- end -}}

{{/* AWS settings shared by every container that talks to S3 */}}
{{- define "winprob.awsEnv" -}}
- name: AWS_DEFAULT_REGION
  value: {{ .Values.aws.region | quote }}
{{- if .Values.aws.credentialsSecret }}
- name: AWS_ACCESS_KEY_ID
  valueFrom:
    secretKeyRef: {name: {{ .Values.aws.credentialsSecret }}, key: AWS_ACCESS_KEY_ID}
- name: AWS_SECRET_ACCESS_KEY
  valueFrom:
    secretKeyRef: {name: {{ .Values.aws.credentialsSecret }}, key: AWS_SECRET_ACCESS_KEY}
- name: AWS_SESSION_TOKEN
  valueFrom:
    secretKeyRef: {name: {{ .Values.aws.credentialsSecret }}, key: AWS_SESSION_TOKEN, optional: true}
{{- end }}
{{- end -}}

{{/* Locked-down container defaults */}}
{{- define "winprob.securityContext" -}}
runAsNonRoot: true
runAsUser: 10001
allowPrivilegeEscalation: false
capabilities:
  drop: ["ALL"]
{{- end -}}
