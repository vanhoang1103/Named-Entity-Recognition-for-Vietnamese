import html

import streamlit as st

from src.inference import predict_text

st.set_page_config(page_title="Vietnamese NER", page_icon="🔎")
st.title("Nhận diện thực thể tiếng Việt")
st.write("Nhập văn bản để nhận diện người (PER), tổ chức (ORG) và địa điểm (LOC).")

model_name = st.selectbox("Mô hình", ["XLM-RoBERTa", "CRF"], index=1)
text = st.text_area(
    "Văn bản",
    value="Nguyễn Văn An đến Hà Nội và làm việc tại Đại học Bách khoa Hà Nội.",
    height=140,
)

if st.button("Nhận diện", type="primary"):
    try:
        tokens, spans = predict_text(text, model_name)
        if not spans:
            st.info("Không phát hiện thực thể trong văn bản.")
        else:
            colors = {
                "PER": "#cfe8ff",
                "ORG": "#d9f7be",
                "LOC": "#ffe7ba",
            }
            by_start = {span["start"]: span for span in spans}
            pieces = []
            index = 0
            while index < len(tokens):
                span = by_start.get(index)
                if span:
                    label = html.escape(span["type"])
                    entity_text = html.escape(span["text"])
                    color = colors.get(span["type"], "#eee")
                    pieces.append(
                        f'<mark style="background:{color};padding:2px 4px;'
                        f'border-radius:4px">{entity_text} '
                        f'<small><b>{label}</b></small></mark>'
                    )
                    index = span["end"]
                else:
                    pieces.append(html.escape(tokens[index]))
                    index += 1
            st.markdown(" ".join(pieces), unsafe_allow_html=True)
            st.subheader("Thực thể tìm được")
            st.dataframe(
                [
                    {"Thực thể": span["text"], "Loại": span["type"]}
                    for span in spans
                ],
                use_container_width=True,
                hide_index=True,
            )
    except (FileNotFoundError, RuntimeError, OSError) as error:
        st.error(str(error))
