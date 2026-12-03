{{/* Chart name */}}
{{- define "ptprca.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* Fully qualified app name; components append -receiver, -wall, -tunnel, -lab */}}
{{- define "ptprca.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 50 | trimSuffix "-" -}}
{{- else -}}
{{- .Release.Name | trunc 50 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{/* Common labels */}}
{{- define "ptprca.labels" -}}
app.kubernetes.io/part-of: {{ include "ptprca.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version | replace "+" "_" }}
{{- end -}}

{{/* Selector labels of one component: include "ptprca.selector" (list . "receiver") */}}
{{- define "ptprca.selector" -}}
{{- $root := index . 0 -}}
app.kubernetes.io/name: {{ include "ptprca.name" $root }}-{{ index . 1 }}
app.kubernetes.io/instance: {{ $root.Release.Name }}
{{- end -}}

{{/* ServiceAccount name */}}
{{- define "ptprca.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "ptprca.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{/* The image every component runs */}}
{{- define "ptprca.image" -}}
{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end -}}

{{/* The store volume's claim */}}
{{- define "ptprca.claim" -}}
{{- default (printf "%s-store" (include "ptprca.fullname" .)) .Values.store.existingClaim -}}
{{- end -}}

{{/* The station's evidence loopback, as the pods reach it */}}
{{- define "ptprca.stationUrl" -}}
{{- if .Values.tunnel.enabled -}}
http://{{ include "ptprca.fullname" . }}-tunnel:8081
{{- else -}}
{{ .Values.station.url }}
{{- end -}}
{{- end -}}

{{/* The simulated station's control port, as the lab reaches it */}}
{{- define "ptprca.simUrl" -}}
{{- if .Values.tunnel.enabled -}}
http://{{ include "ptprca.fullname" . }}-tunnel:8085
{{- else -}}
{{ .Values.simulation.url }}
{{- end -}}
{{- end -}}

{{/* MODEL@URL of the RCA model, or nothing */}}
{{- define "ptprca.analystLlm" -}}
{{- if and .Values.analyst.model .Values.analyst.baseUrl -}}
{{ .Values.analyst.model }}@{{ .Values.analyst.baseUrl }}
{{- end -}}
{{- end -}}
