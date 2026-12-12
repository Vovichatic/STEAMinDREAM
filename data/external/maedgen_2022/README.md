# Измеренные импульсы Maedgen и соавторов

Данные для статьи Patrick Maedgen, Benjamin Wellons, Shikha Prasad, Jian Tao, *Improving Pulse Shape Discrimination in Organic Scintillation Detectors by Understanding Underlying Data Structure*, Nuclear Technology 208(10), 1522–1539, 2022. [Статья](https://doi.org/10.1080/00295450.2022.2045533) · [репозиторий авторов](https://github.com/NeutronNeutrinoSensing/PSDwithML).

Скачано из каталога `data` на ревизии `64292f613280d8f251a91ef058edeffaea20b53a`. По README авторов, сигналы записаны CoMPASS, затем обработаны и отобраны по ToF. Столбцы `0`–`495` — значения формы с шагом 2 нс, далее `event_index`, `height`, `TTT`, `label` (0 = гамма, 1 = нейтрон). Названия файлов содержат `PSDCut`, поэтому выборку считаем предварительно отобранной, а метки — метками опубликованного набора. В CSV нет калиброванной энергии, исходного ToF или идентификатора сеанса.

| Файл в `raw/` | Строки | SHA-256 |
|---|---:|---|
| `Gamma_EC_ToF2_G8143_N8127_PSDCut_CorrectedPulses1_validation.csv` | 2197 | `aa1c48cba0b02f8c1583406c2396554774e79ade8c30f5f3cd73baebccff406e` |
| `Neutron_EC_ToF2_G8143_N8127_PSDCut_CorrectedPulses1_validation.csv` | 2197 | `71cff4bfacc5651e99ac22e2e062360a3f41bb7d8d13e81d18bcc7c67d6bd49d` |

Все 4394 формы уникальны по точному совпадению отсчётов. Множество из 2197 индексов одинаково в обоих файлах. Скрипт удерживает одинаковые индексы вместе и формирует десять блоков по порядку уникальных индексов. Эти блоки оценивают перенос внутри одного экспорта. Срез по заряду из префикса использует только обучающий квартиль. Столбцы с `height`, `TTT` и метаданными не входят в модели. Исходные CSV в `raw/` игнорируются Git.

Чтобы восстановить файлы после клонирования, запустите из корня проекта:

```powershell
$psdRevision = '64292f613280d8f251a91ef058edeffaea20b53a'
$psdDirectory = New-Item -ItemType Directory -Force 'data/external/maedgen_2022/raw'
foreach ($psdClass in @('Gamma', 'Neutron')) {
  $psdName = "${psdClass}_EC_ToF2_G8143_N8127_PSDCut_CorrectedPulses1_validation.csv"
  $psdUrl = "https://raw.githubusercontent.com/NeutronNeutrinoSensing/PSDwithML/$psdRevision/data/$psdName"
  Invoke-WebRequest -Uri $psdUrl -OutFile (Join-Path $psdDirectory.FullName $psdName)
}
```

При загрузке бенчмарк сверяет SHA-256. Применение результатов, полученных на этом экспорте, к другим детекторам требует проверки на новых сеансах.
